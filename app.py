import gradio as gr
import numpy as np
import random
import torch
import spaces
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
from optimization import optimize_pipeline_
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3
import math
import os

# --- Model Loading ---
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

# Scheduler configuration for Lightning
scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

# Initialize scheduler with Lightning config
scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

# Load the model pipeline
pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", 
                                                 scheduler=scheduler,
                                                 torch_dtype=dtype).to(device)
pipe.load_lora_weights(
        "2vXpSwA7/iroiro-lora", 
        weight_name="qwen_lora/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16_dim1.safetensors"
    )
pipe.fuse_lora()

# Apply the same optimizations from the first version
pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())

# --- Ahead-of-time compilation ---
optimize_pipeline_(pipe, image=[Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))], prompt="prompt")

# --- UI Constants and Helpers ---
MAX_SEED = np.iinfo(np.int32).max

# 固定プロンプト定義
PROMPTS = {
    "front": "Move the camera to a front-facing position so the full body of the character is visible. The character stands with both arms extended slightly downward and close to the thighs, keeping the body evenly balanced on both sides. Background is plain white.",
    "back": "Move the camera to a back-facing position so the full body of the character is visible. The character stands with both arms extended slightly downward and close to the thighs, keeping the body evenly balanced on both sides. Background is plain white.",
    "left": "Move the camera to a side view (profile) from the left so the full body of the character is visible. The character stands with both arms extended slightly downward and close to the thighs, keeping the body evenly balanced. Background is plain white.",
    "right": "Move the camera to a side view (profile) from the right so the full body of the character is visible. The character stands with both arms extended slightly downward and close to the thighs, keeping the body evenly balanced. Background is plain white."
}

def generate_single_view(input_images, prompt, seed, num_inference_steps, true_guidance_scale):
    """単一の視点の画像を生成"""
    negative_prompt = " "
    generator = torch.Generator(device=device).manual_seed(seed)
    
    print(f"Generating with prompt: '{prompt}'")
    print(f"Seed: {seed}, Steps: {num_inference_steps}, Guidance: {true_guidance_scale}")
    
    # Generate the image
    result = pipe(
        image=input_images if input_images else None,
        prompt=prompt,
        height=None,
        width=None,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images
    
    return result[0]

# --- Main Inference Function ---
@spaces.GPU(duration=300)
def generate_turnaround(
    images,
    seed=42,
    randomize_seed=False,
    true_guidance_scale=1.0,
    num_inference_steps=4,
    progress=gr.Progress(track_tqdm=True),
):
    """
    入力画像から4つの視点（正面、背面、左側面、右側面）の立ち絵を生成
    """
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    
    # 入力画像の読み込み
    pil_images = []
    if images is not None:
        for item in images:
            try:
                if isinstance(item[0], Image.Image):
                    pil_images.append(item[0].convert("RGB"))
                elif isinstance(item[0], str):
                    pil_images.append(Image.open(item[0]).convert("RGB"))
                elif hasattr(item, "name"):
                    pil_images.append(Image.open(item.name).convert("RGB"))
            except Exception:
                continue
    
    if not pil_images:
        return [None, None, None, None], seed, "エラー: 入力画像をアップロードしてください"
    
    results = []
    
    # 1. 正面立ち絵を生成
    progress(0.25, desc="正面立ち絵を生成中...")
    front_image = generate_single_view(pil_images, PROMPTS["front"], seed, num_inference_steps, true_guidance_scale)
    results.append(front_image)
    
    # 2. 正面立ち絵を入力として背面を生成
    progress(0.50, desc="背面立ち絵を生成中...")
    back_image = generate_single_view([front_image], PROMPTS["back"], seed+1, num_inference_steps, true_guidance_scale)
    results.append(back_image)
    
    # 3. 正面立ち絵を入力として左側面を生成
    progress(0.75, desc="左側面立ち絵を生成中...")
    left_image = generate_single_view([front_image], PROMPTS["left"], seed+2, num_inference_steps, true_guidance_scale)
    results.append(left_image)
    
    # 4. 正面立ち絵を入力として右側面を生成
    progress(1.0, desc="右側面立ち絵を生成中...")
    right_image = generate_single_view([front_image], PROMPTS["right"], seed+3, num_inference_steps, true_guidance_scale)
    results.append(right_image)
    
    return results, seed, "✅ 4視点の立ち絵生成が完了しました"

# --- UI Layout ---
css = """
#col-container {
    margin: 0 auto;
    max-width: 1200px;
}
.view-label {
    text-align: center;
    font-weight: bold;
    margin-top: 10px;
}
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown("# キャラクター4視点立ち絵自動生成")
    gr.Markdown("キャラクター画像をアップロードすると、正面・背面・左側面・右側面の4つの立ち絵を自動生成します")
    
    with gr.Column(elem_id="col-container"):
        with gr.Row():
            input_images = gr.Gallery(
                label="入力画像（キャラクター画像をアップロード）", 
                show_label=True, 
                type="pil", 
                interactive=True,
                height=400
            )
        
        run_button = gr.Button("🎨 4視点立ち絵を生成", variant="primary", size="lg")
        
        status_text = gr.Textbox(label="ステータス", interactive=False)
        
        with gr.Row():
            with gr.Column():
                result_front = gr.Image(label="正面", type="pil", height=400)
            with gr.Column():
                result_back = gr.Image(label="背面", type="pil", height=400)
        
        with gr.Row():
            with gr.Column():
                result_left = gr.Image(label="左側面", type="pil", height=400)
            with gr.Column():
                result_right = gr.Image(label="右側面", type="pil", height=400)

        with gr.Accordion("⚙️ 詳細設定", open=False):
            seed = gr.Slider(
                label="Seed",
                minimum=0,
                maximum=MAX_SEED,
                step=1,
                value=0,
            )

            randomize_seed = gr.Checkbox(label="ランダムシード", value=True)

            with gr.Row():
                true_guidance_scale = gr.Slider(
                    label="True guidance scale",
                    minimum=1.0,
                    maximum=10.0,
                    step=0.1,
                    value=1.0
                )

                num_inference_steps = gr.Slider(
                    label="生成ステップ数",
                    minimum=1,
                    maximum=40,
                    step=1,
                    value=4,
                )

    def update_results(results, seed, status):
        """結果を個別の画像コンポーネントに分配"""
        return results[0], results[1], results[2], results[3], seed, status

    run_button.click(
        fn=generate_turnaround,
        inputs=[
            input_images,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
        ],
        outputs=[gr.State(), seed, status_text],
    ).then(
        fn=update_results,
        inputs=[gr.State(), seed, status_text],
        outputs=[result_front, result_back, result_left, result_right, seed, status_text]
    )

if __name__ == "__main__":
    demo.launch()
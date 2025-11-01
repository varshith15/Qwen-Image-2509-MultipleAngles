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

# Initialize scheduler
scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

# Load model
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    scheduler=scheduler,
    torch_dtype=dtype
).to(device)

pipe.load_lora_weights(
    "2vXpSwA7/iroiro-lora",
    weight_name="qwen_lora/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16_dim1.safetensors"
)
pipe.fuse_lora(lora_scale=0.7)

pipe.load_lora_weights(
    "dx8152/Qwen-Edit-2509-Multiple-angles",
    weight_name="多角度.safetensors"
)
pipe.fuse_lora(lora_scale=1.0)

pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
optimize_pipeline_(pipe, image=[Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))], prompt="prompt")

# --- Constants ---
MAX_SEED = np.iinfo(np.int32).max

# プルダウンの定義（value は実際に送る中国語のみ）
CAMERA_CHOICES = [
    {
        "label": "镜头方向左回转45度,カメラを左に45度回転,Rotate camera 45° left,パン左45度（Pan Left 45°）",
        "value": "镜头方向左回转45度",
    },
    {
        "label": "镜头向右回转45度,カメラを右に45度回転,Rotate camera 45° right,パン右45度（Pan Right 45°）",
        "value": "镜头向右回转45度",
    },
    {
        "label": "镜头方向左回转90度,カメラを左に90度回転,Rotate camera 90° left,パン左45度（Pan Left 90°）",
        "value": "镜头方向左回转90度",
    },
    {
        "label": "镜头向右回转90度,カメラを右に90度回転,Rotate camera 90° right,パン右45度（Pan Right 90°）",
        "value": "镜头向右回转90度",
    },
    {
        "label": "将镜头转为俯视,カメラを上から見下ろす視点に切り替える,Switch to top-down view,上から全体を見下ろす（トップビュー / Top-down View）",
        "value": "将镜头转为俯视",
    },
    {
        "label": "将镜头转为仰视,カメラを下から見上げる視点に切り替える,Switch to low-angle view,被写体を下から強調して映す（ローアングル / Low Angle）",
        "value": "将镜头转为仰视",
    },
    {
        "label": "镜头转相机平面视,カメラを平面視に切り替える,Switch to orthographic view,真横からの視点（オルソビュー / Orthographic）",
        "value": "镜头转相机平面视",
    },
    {
        "label": "将镜头转为特写镜头,カメラをクローズアップに切り替える,Switch to close-up lens,被写体に寄る（望遠・ズームイン / Close-up / Zoom In）",
        "value": "将镜头转为特写镜头",
    },
    {
        "label": "将镜头转为中近景镜头,カメラをややクローズアップに切り替える,Switch to medium close-up lens,被写体の上半身や顔周辺を中心に映す（中近景 / Medium Close-up）",
        "value": "将镜头转为中近景镜头",
    },
    {
        "label": "镜头转为广角镜头,カメラをズームアウトに切り替える,Switch to wide-angle lens,広い範囲を捉える（広角 / Wide Angle）",
        "value": "镜头转为广角镜头",
    },
    {
        "label": "拉远镜头以拍摄被摄体全景,被写体の全容を映すようにカメラを引く,Pull back the camera to capture the whole subject,被写体全体を画面に収めるためにカメラを後退させる（ドリーアウト / Zoom Out / Full view）",
        "value": "拉远镜头以拍摄被摄体全景",
    },
    {
        "label": "将镜头移动到被摄体正面,カメラを被写体の正面に移動する,Move the camera to the front of the subject,被写体の正面にカメラを配置し、正面ショットを撮影する（フロントビュー / Front shot）",
        "value": "将镜头移动到被摄体正面",
    },
    {
        "label": "将镜头移动到被摄体背后,カメラを被写体の背面に移動する,Move camera behind the subject,被写体の背後へ回り込み、後ろから撮影する（背面ショット / Behind-the-subject shot）",
        "value": "将镜头移动到被摄体背后",
    },
]

# 自由入力オプション
CUSTOM_OPTION_VALUE = "__custom__"
CUSTOM_OPTION_LABEL = "自由入力 / Custom"

def _append_prompt(base: str, extra: str) -> str:
    """末尾にユーザー指定のプロンプトを追記（空なら変更なし）"""
    extra = (extra or "").strip()
    return (base if not extra else f"{base} {extra}").strip()

def generate_single_view(input_images, prompt, seed, num_inference_steps, true_guidance_scale):
    generator = torch.Generator(device=device).manual_seed(seed)
    result = pipe(
        image=input_images if input_images else None,
        prompt=prompt,
        negative_prompt=" ",
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images
    return result[0]

@spaces.GPU()
def generate_from_dropdown(
    image,
    dropdown_value,
    custom,
    extra_prompt="",
    seed=42,
    randomize_seed=False,
    true_guidance_scale=1.0,
    num_inference_steps=4,
    progress=gr.Progress(track_tqdm=True),
):
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    if image is None:
        return None, seed, "エラー: 入力画像をアップロードしてください", ""

    if isinstance(image, Image.Image):
        input_image = image.convert("RGB")
    else:
        input_image = Image.open(image).convert("RGB")

    pil_images = [input_image]

    if dropdown_value == CUSTOM_OPTION_VALUE:
        base = (custom or "").strip()
        if not base:
            return None, seed, "エラー: 自由入力のプロンプトを入力してください", ""
    else:
        base = dropdown_value or CAMERA_CHOICES[0]["value"]

    final_prompt = _append_prompt(base, extra_prompt)

    progress(0.6, desc="画像生成中...")
    out = generate_single_view(pil_images, final_prompt, seed, num_inference_steps, true_guidance_scale)
    progress(1.0, desc="完了")

    return out, seed, "1枚生成しました（PNG）", final_prompt

# --- UI ---
css = """
/* レイアウトとカード風スタイル */
#app-wrap {margin: 0 auto; max-width: 1200px;}
.notice {
  background: #fff8e1;
  border: 1px solid #facc15;
  color: #713f12;
  padding: 12px 14px;
  border-radius: 12px;
  font-weight: 600;
  line-height: 1.5;
  margin-bottom: 10px;
}
.card {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 14px;
  padding: 14px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.small {
  font-size: 12px;
  color: #6b7280;
}
.preview {
  background: #f9fafb;
  border: 1px dashed #cbd5e1;
  border-radius: 10px;
  padding: 8px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  white-space: pre-wrap;
}
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎥 カメラワーク選択")
    with gr.Column(elem_id="app-wrap"):
        gr.HTML(
            "<div class='notice'>"
            "注意：他者が作成した画像のアップロードはご遠慮ください。権利侵害の可能性があります。"
            "</div>"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="入力画像", type="pil", height=420)

            with gr.Column(scale=1, elem_classes=["card"]):
                dropdown = gr.Dropdown(
                    label="カメラワーク（説明付き）",
                    choices=[(item["label"], item["value"]) for item in CAMERA_CHOICES] + [(CUSTOM_OPTION_LABEL, CUSTOM_OPTION_VALUE)],
                    value=CAMERA_CHOICES[0]["value"],
                    allow_custom_value=False,   # ★ ユーザーは「自由入力」オプションを選んでテキストボックスに入力
                    interactive=True,
                )

                custom = gr.Textbox(
                    label="自由入力／中国語or英語がおすすめ",
                    placeholder="例: 将镜头转为斜俯视 并 拉远镜头",
                    visible=False,
                    lines=2
                )

                extra_prompt = gr.Textbox(
                    label="追加プロンプト（任意・末尾に付加／中国語or英語がおすすめ）",
                    placeholder="例:被摄体是一名女孩子",
                    lines=2
                )

                with gr.Row():
                    seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=0)
                    randomize_seed = gr.Checkbox(label="ランダムシード", value=True)

                with gr.Row():
                    true_guidance_scale = gr.Slider(label="True guidance scale", minimum=1.0, maximum=10.0, step=0.1, value=1.0)
                    num_inference_steps = gr.Slider(label="生成ステップ数", minimum=1, maximum=40, step=1, value=4)

                run_button = gr.Button("この設定で生成", variant="primary")

                # プレビュー（選択中の中国語、最終送信文）
                selected = gr.Textbox(label="選択中のカメラプロンプト", value=CAMERA_CHOICES[0]["value"], interactive=False)
                final_prompt_preview = gr.Textbox(label="最終的に送信されるプロンプト（＋追記）", value="", interactive=False)

                # 選択/入力のたびにプレビュー更新 & 自由入力欄の表示切り替え
                def _sync(v, extra, custom_text):
                    is_custom = (v == CUSTOM_OPTION_VALUE)
                    base = (custom_text.strip() if is_custom else (v or CAMERA_CHOICES[0]["value"]))
                    # 空の自由入力はプレビューでは空表示（エラーは実行時に出す）
                    final = _append_prompt(base, extra) if base else ""
                    return (
                        base,                              # selected
                        final,                             # final_prompt_preview
                        gr.update(visible=is_custom),      # custom visibility
                    )

                dropdown.change(
                    fn=_sync,
                    inputs=[dropdown, extra_prompt, custom],
                    outputs=[selected, final_prompt_preview, custom]
                )
                extra_prompt.change(
                    fn=_sync,
                    inputs=[dropdown, extra_prompt, custom],
                    outputs=[selected, final_prompt_preview, custom]
                )
                custom.change(
                    fn=_sync,
                    inputs=[dropdown, extra_prompt, custom],
                    outputs=[selected, final_prompt_preview, custom]
                )

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["card"]):
                result_image = gr.Image(label="出力画像", type="pil", format="png", height=520, show_download_button=True)
                status_text = gr.Textbox(label="ステータス", interactive=False)

                gr.Markdown("**送信プロンプト（確認用）**")
                final_prompt_small = gr.Textbox(show_label=False, interactive=False, elem_classes=["preview", "small"])

    # 実行ボタンの配線（custom を追加で渡す）
    run_button.click(
        fn=generate_from_dropdown,
        inputs=[input_image, dropdown, custom, extra_prompt, seed, randomize_seed, true_guidance_scale, num_inference_steps],
        outputs=[result_image, seed, status_text, final_prompt_small],
    )

if __name__ == "__main__":
    demo.launch()

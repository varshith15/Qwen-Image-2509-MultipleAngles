"""
Video processing script for Qwen-Image-Edit-2509 Multiple Angles
Processes video files frame by frame using the same pipeline as the image processor
"""

import argparse
import os
import sys
import math
import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from diffusers import FlowMatchEulerDiscreteScheduler
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

# optimization is only needed for HuggingFace Spaces deployment
try:
    from optimization import optimize_pipeline_
    HAS_OPTIMIZATION = True
except ImportError:
    HAS_OPTIMIZATION = False
    print("Note: optimization module not available (only needed for HuggingFace Spaces)")

# Camera operation options (in Chinese as the model expects)
CAMERA_OPTIONS = {
    "rotate_left_45": "镜头方向左回转45度",
    "rotate_right_45": "镜头向右回转45度",
    "rotate_left_90": "镜头方向左回转90度",
    "rotate_right_90": "镜头向右回转90度",
    "top_down": "将镜头转为俯视",
    "low_angle": "将镜头转为仰视",
    "close_up": "将镜头转为特写镜头",
    "medium_close_up": "将镜头转为中近景镜头",
    "zoom_out": "将镜头转为拉远镜头",
}

def setup_pipeline(device="cuda"):
    """Initialize the Qwen Image Edit pipeline"""
    print("Loading model...")
    dtype = torch.bfloat16
    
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
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2509",
        scheduler=scheduler,
        torch_dtype=dtype
    ).to(device)
    
    print("Loading LoRA weights...")
    pipe.load_lora_weights(
        "2vXpSwA7/iroiro-lora",
        weight_name="qwen_lora/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16_dim1.safetensors"
    )
    pipe.fuse_lora(lora_scale=1.0)
    
    pipe.load_lora_weights(
        "dx8152/Qwen-Edit-2509-Multiple-angles",
        weight_name="镜头转换.safetensors",
    )
    pipe.fuse_lora(lora_scale=1.0)
    
    pipe.transformer.__class__ = QwenImageTransformer2DModel
    pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
    
    if HAS_OPTIMIZATION:
        print("Optimizing pipeline...")
        optimize_pipeline_(pipe, image=[Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))], prompt="prompt")
    else:
        print("Skipping optimization (not available locally)")
    
    print("Pipeline ready!")
    return pipe

def extract_frames(video_path, output_dir, max_frames=None, skip_frames=1):
    """
    Extract frames from video
    
    Args:
        video_path: Path to input video
        output_dir: Directory to save frames
        max_frames: Maximum number of frames to extract (None for all)
        skip_frames: Process every Nth frame (1 = all frames, 2 = every other frame, etc.)
    
    Returns:
        List of frame paths, fps, frame dimensions
    """
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video info: {width}x{height} @ {fps} fps, {total_frames} total frames")
    
    frame_paths = []
    frame_idx = 0
    extracted_count = 0
    
    pbar = tqdm(total=min(total_frames, max_frames) if max_frames else total_frames, desc="Extracting frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Only process every Nth frame
        if frame_idx % skip_frames == 0:
            if max_frames and extracted_count >= max_frames:
                break
            
            frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.png")
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)
            extracted_count += 1
            pbar.update(1)
        
        frame_idx += 1
    
    cap.release()
    pbar.close()
    
    print(f"Extracted {len(frame_paths)} frames")
    return frame_paths, fps, (width, height)

def process_frame(pipe, frame_path, prompt, seed, num_inference_steps, true_guidance_scale, device="cuda"):
    """Process a single frame through the pipeline"""
    # Load and convert frame
    input_image = Image.open(frame_path).convert("RGB")
    pil_images = [input_image]
    
    # Generate with the pipeline
    generator = torch.Generator(device=device).manual_seed(seed)
    result = pipe(
        image=pil_images,
        prompt=prompt,
        negative_prompt=" ",
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images
    
    return result[0]

def process_video_frames(pipe, frame_paths, output_dir, prompt, seed=0, 
                        num_inference_steps=4, true_guidance_scale=1.0, device="cuda"):
    """
    Process all frames through the pipeline
    
    Args:
        pipe: The initialized pipeline
        frame_paths: List of frame paths
        output_dir: Directory to save processed frames
        prompt: Camera operation prompt (in Chinese)
        seed: Random seed for reproducibility
        num_inference_steps: Number of inference steps
        true_guidance_scale: Guidance scale
        device: Device to use
    
    Returns:
        List of processed frame paths
    """
    os.makedirs(output_dir, exist_ok=True)
    processed_paths = []
    
    for i, frame_path in enumerate(tqdm(frame_paths, desc="Processing frames")):
        # Use a different seed for each frame to add variation
        frame_seed = seed + i
        
        # Process the frame
        output_image = process_frame(
            pipe, frame_path, prompt, frame_seed, 
            num_inference_steps, true_guidance_scale, device
        )
        
        # Save processed frame
        output_path = os.path.join(output_dir, f"processed_{i:06d}.png")
        output_image.save(output_path)
        processed_paths.append(output_path)
    
    return processed_paths

def create_video_from_frames(frame_paths, output_path, fps, original_size=None):
    """
    Create video from processed frames
    
    Args:
        frame_paths: List of processed frame paths
        output_path: Output video path
        fps: Frames per second
        original_size: Optional tuple (width, height) to resize frames to original size
    """
    if not frame_paths:
        raise ValueError("No frames to process")
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(frame_paths[0])
    height, width = first_frame.shape[:2]
    
    # If original size specified, use it
    if original_size:
        width, height = original_size
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame_path in tqdm(frame_paths, desc="Creating video"):
        frame = cv2.imread(frame_path)
        
        # Resize if needed
        if original_size and (frame.shape[1] != width or frame.shape[0] != height):
            frame = cv2.resize(frame, (width, height))
        
        out.write(frame)
    
    out.release()
    print(f"Video saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Process video with Qwen Image Edit Multiple Angles")
    parser.add_argument("input_video", type=str, help="Path to input video file")
    parser.add_argument("--output", type=str, default=None, help="Output video path (default: input_processed.mp4)")
    parser.add_argument("--operation", type=str, default="rotate_left_45", 
                       choices=list(CAMERA_OPTIONS.keys()),
                       help="Camera operation to apply")
    parser.add_argument("--custom-prompt", type=str, default=None,
                       help="Custom prompt in Chinese (overrides --operation)")
    parser.add_argument("--extra-prompt", type=str, default="",
                       help="Additional prompt text to append")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--steps", type=int, default=4, help="Number of inference steps")
    parser.add_argument("--guidance-scale", type=float, default=1.0, help="True guidance scale")
    parser.add_argument("--max-frames", type=int, default=None, 
                       help="Maximum number of frames to process (for testing)")
    parser.add_argument("--skip-frames", type=int, default=1,
                       help="Process every Nth frame (1=all, 2=every other, etc.)")
    parser.add_argument("--keep-frames", action="store_true",
                       help="Keep extracted and processed frames")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    parser.add_argument("--work-dir", type=str, default="./video_work",
                       help="Working directory for temporary frames")
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.input_video):
        print(f"Error: Input video not found: {args.input_video}")
        sys.exit(1)
    
    # Set output path
    if args.output is None:
        input_path = Path(args.input_video)
        args.output = str(input_path.parent / f"{input_path.stem}_processed.mp4")
    
    # Prepare prompt
    if args.custom_prompt:
        prompt = args.custom_prompt
    else:
        prompt = CAMERA_OPTIONS[args.operation]
    
    if args.extra_prompt:
        prompt = f"{prompt} {args.extra_prompt}"
    
    print(f"Using prompt: {prompt}")
    
    # Create working directories
    extract_dir = os.path.join(args.work_dir, "extracted")
    processed_dir = os.path.join(args.work_dir, "processed")
    
    # Setup pipeline
    pipe = setup_pipeline(args.device)
    
    # Extract frames
    print("\n=== Extracting frames ===")
    frame_paths, fps, original_size = extract_frames(
        args.input_video, extract_dir, 
        max_frames=args.max_frames,
        skip_frames=args.skip_frames
    )
    
    # Adjust FPS if we're skipping frames
    if args.skip_frames > 1:
        fps = fps / args.skip_frames
        print(f"Adjusted FPS to {fps} due to frame skipping")
    
    # Process frames
    print("\n=== Processing frames ===")
    processed_paths = process_video_frames(
        pipe, frame_paths, processed_dir, prompt,
        seed=args.seed,
        num_inference_steps=args.steps,
        true_guidance_scale=args.guidance_scale,
        device=args.device
    )
    
    # Create output video
    print("\n=== Creating output video ===")
    create_video_from_frames(processed_paths, args.output, fps, original_size)
    
    # Cleanup
    if not args.keep_frames:
        print("\n=== Cleaning up temporary frames ===")
        import shutil
        shutil.rmtree(args.work_dir)
        print("Temporary frames deleted")
    else:
        print(f"\n=== Frames saved in {args.work_dir} ===")
    
    print(f"\n✓ Done! Output saved to: {args.output}")

if __name__ == "__main__":
    main()


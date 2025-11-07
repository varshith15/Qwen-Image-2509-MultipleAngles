"""
Batch video processing script for Qwen-Image-Edit-2509 Multiple Angles
Processes multiple videos with the same or different camera operations
"""

import argparse
import os
import sys
import json
from pathlib import Path
from process_video import setup_pipeline, extract_frames, process_video_frames, create_video_from_frames, CAMERA_OPTIONS

# Suppress the optimization note when importing from process_video
import warnings
warnings.filterwarnings("ignore")

def load_batch_config(config_file):
    """Load batch processing configuration from JSON file"""
    with open(config_file, 'r') as f:
        return json.load(f)

def process_batch(config, device="cuda"):
    """
    Process multiple videos according to configuration
    
    Config format:
    {
        "videos": [
            {
                "input": "video1.mp4",
                "output": "video1_processed.mp4",
                "operation": "rotate_left_45",
                "custom_prompt": null,
                "extra_prompt": "",
                "seed": 0,
                "steps": 4,
                "guidance_scale": 1.0,
                "skip_frames": 1
            },
            ...
        ]
    }
    """
    # Setup pipeline once for all videos
    pipe = setup_pipeline(device)
    
    videos = config.get("videos", [])
    print(f"\n=== Processing {len(videos)} videos ===\n")
    
    for idx, video_config in enumerate(videos, 1):
        input_video = video_config["input"]
        
        if not os.path.exists(input_video):
            print(f"❌ Video {idx}/{len(videos)}: Input not found: {input_video}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing video {idx}/{len(videos)}: {input_video}")
        print(f"{'='*60}")
        
        # Get configuration
        output_path = video_config.get("output", None)
        if output_path is None:
            input_path = Path(input_video)
            output_path = str(input_path.parent / f"{input_path.stem}_processed.mp4")
        
        operation = video_config.get("operation", "rotate_left_45")
        custom_prompt = video_config.get("custom_prompt", None)
        extra_prompt = video_config.get("extra_prompt", "")
        seed = video_config.get("seed", 0)
        steps = video_config.get("steps", 4)
        guidance_scale = video_config.get("guidance_scale", 1.0)
        skip_frames = video_config.get("skip_frames", 1)
        max_frames = video_config.get("max_frames", None)
        
        # Prepare prompt
        if custom_prompt:
            prompt = custom_prompt
        else:
            prompt = CAMERA_OPTIONS.get(operation, CAMERA_OPTIONS["rotate_left_45"])
        
        if extra_prompt:
            prompt = f"{prompt} {extra_prompt}"
        
        print(f"  Operation: {operation}")
        print(f"  Prompt: {prompt}")
        print(f"  Output: {output_path}")
        
        # Create working directories
        work_dir = f"./batch_work/video_{idx}"
        extract_dir = os.path.join(work_dir, "extracted")
        processed_dir = os.path.join(work_dir, "processed")
        
        try:
            # Extract frames
            print("\n  Extracting frames...")
            frame_paths, fps, original_size = extract_frames(
                input_video, extract_dir, 
                max_frames=max_frames,
                skip_frames=skip_frames
            )
            
            # Adjust FPS if we're skipping frames
            if skip_frames > 1:
                fps = fps / skip_frames
            
            # Process frames
            print("\n  Processing frames...")
            processed_paths = process_video_frames(
                pipe, frame_paths, processed_dir, prompt,
                seed=seed,
                num_inference_steps=steps,
                true_guidance_scale=guidance_scale,
                device=device
            )
            
            # Create output video
            print("\n  Creating output video...")
            create_video_from_frames(processed_paths, output_path, fps, original_size)
            
            print(f"\n  ✓ Success! Saved to: {output_path}")
            
        except Exception as e:
            print(f"\n  ❌ Error processing video: {str(e)}")
            continue
        
        finally:
            # Cleanup temporary files
            import shutil
            if os.path.exists(work_dir):
                shutil.rmtree(work_dir)
    
    print(f"\n{'='*60}")
    print("Batch processing complete!")
    print(f"{'='*60}\n")

def create_example_config(output_file="batch_config.json"):
    """Create an example batch configuration file"""
    example_config = {
        "videos": [
            {
                "input": "video1.mp4",
                "output": "video1_rotated_left.mp4",
                "operation": "rotate_left_45",
                "custom_prompt": None,
                "extra_prompt": "",
                "seed": 0,
                "steps": 4,
                "guidance_scale": 1.0,
                "skip_frames": 1,
                "max_frames": None
            },
            {
                "input": "video2.mp4",
                "output": "video2_closeup.mp4",
                "operation": "close_up",
                "custom_prompt": None,
                "extra_prompt": "Subject is outdoors",
                "seed": 42,
                "steps": 4,
                "guidance_scale": 1.0,
                "skip_frames": 2,
                "max_frames": 100
            },
            {
                "input": "video3.mp4",
                "output": "video3_custom.mp4",
                "operation": None,
                "custom_prompt": "将镜头转为斜俯视 并 拉远镜头",
                "extra_prompt": "",
                "seed": 123,
                "steps": 8,
                "guidance_scale": 1.5,
                "skip_frames": 1,
                "max_frames": None
            }
        ]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(example_config, f, indent=2, ensure_ascii=False)
    
    print(f"Example configuration saved to: {output_file}")
    print("\nEdit this file with your video paths and settings, then run:")
    print(f"  python batch_process_videos.py --config {output_file}")

def main():
    parser = argparse.ArgumentParser(
        description="Batch process multiple videos with Qwen Image Edit Multiple Angles",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create example config file
  python batch_process_videos.py --create-config
  
  # Process videos from config file
  python batch_process_videos.py --config batch_config.json
  
  # Process all MP4 files in a directory with same operation
  python batch_process_videos.py --dir ./videos --operation rotate_left_45
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=str, help="Path to batch configuration JSON file")
    group.add_argument("--dir", type=str, help="Directory containing videos to process")
    group.add_argument("--create-config", action="store_true", help="Create example config file")
    
    # Options for directory mode
    parser.add_argument("--operation", type=str, default="rotate_left_45",
                       choices=list(CAMERA_OPTIONS.keys()),
                       help="Camera operation (for --dir mode)")
    parser.add_argument("--pattern", type=str, default="*.mp4",
                       help="File pattern to match (for --dir mode)")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory (for --dir mode, default: same as input)")
    parser.add_argument("--suffix", type=str, default="_processed",
                       help="Output file suffix (for --dir mode)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--steps", type=int, default=4, help="Number of inference steps")
    parser.add_argument("--guidance-scale", type=float, default=1.0, help="True guidance scale")
    parser.add_argument("--skip-frames", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames per video")
    
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Create example config
    if args.create_config:
        create_example_config()
        return
    
    # Load from config file
    if args.config:
        if not os.path.exists(args.config):
            print(f"Error: Config file not found: {args.config}")
            sys.exit(1)
        
        config = load_batch_config(args.config)
        process_batch(config, device=args.device)
        return
    
    # Process directory
    if args.dir:
        if not os.path.exists(args.dir):
            print(f"Error: Directory not found: {args.dir}")
            sys.exit(1)
        
        # Find all matching videos
        video_dir = Path(args.dir)
        video_files = list(video_dir.glob(args.pattern))
        
        if not video_files:
            print(f"No videos found matching pattern '{args.pattern}' in {args.dir}")
            sys.exit(1)
        
        # Create config from directory
        output_dir = Path(args.output_dir) if args.output_dir else video_dir
        output_dir.mkdir(exist_ok=True)
        
        videos = []
        for video_file in video_files:
            output_name = f"{video_file.stem}{args.suffix}{video_file.suffix}"
            videos.append({
                "input": str(video_file),
                "output": str(output_dir / output_name),
                "operation": args.operation,
                "custom_prompt": None,
                "extra_prompt": "",
                "seed": args.seed,
                "steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "skip_frames": args.skip_frames,
                "max_frames": args.max_frames,
            })
        
        config = {"videos": videos}
        process_batch(config, device=args.device)

if __name__ == "__main__":
    main()


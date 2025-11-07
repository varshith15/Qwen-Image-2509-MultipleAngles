#!/bin/bash

# Example script for video processing with Qwen-Image-Edit-2509

echo "==================================="
echo "Video Processing Examples"
echo "==================================="
echo ""

# Example 1: Basic usage - rotate camera left
echo "Example 1: Rotate camera 45° left"
echo "Command: python process_video.py input.mp4 --operation rotate_left_45"
echo ""

# Example 2: Quick test with first 50 frames
echo "Example 2: Quick test (first 50 frames only)"
echo "Command: python process_video.py input.mp4 --operation close_up --max-frames 50"
echo ""

# Example 3: Faster processing by skipping frames
echo "Example 3: Fast processing (every 2nd frame)"
echo "Command: python process_video.py input.mp4 --operation zoom_out --skip-frames 2"
echo ""

# Example 4: Custom prompt in Chinese
echo "Example 4: Custom camera operation"
echo "Command: python process_video.py input.mp4 --custom-prompt '将镜头转为斜俯视 并 拉远镜头'"
echo ""

# Example 5: High quality with extra prompt
echo "Example 5: High quality with context"
echo "Command: python process_video.py input.mp4 --operation top_down --extra-prompt 'Subject is a girl' --steps 8"
echo ""

# Example 6: Multiple operations in sequence
echo "Example 6: Process multiple videos with different operations"
cat << 'EOF'
#!/bin/bash
for operation in rotate_left_45 rotate_right_45 close_up zoom_out; do
    python process_video.py input.mp4 \
        --output "output_${operation}.mp4" \
        --operation $operation \
        --max-frames 100
done
EOF
echo ""

echo "==================================="
echo "To run any example, copy the command and replace 'input.mp4' with your video file."
echo "For more options, run: python process_video.py --help"
echo "==================================="


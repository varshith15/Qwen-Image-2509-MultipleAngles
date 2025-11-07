# Video Temporal Consistency Guide

## Problem
When processing video frames independently, each frame gets different results causing:
- Subjects at varying heights/positions
- Inconsistent styling and details
- Jarring transitions between frames
- Overall lack of video "flow"

## Solutions Implemented

The enhanced `process_video.py` now includes three strategies to improve temporal consistency:

### 1. **Fixed Seed Mode (Recommended)** 
```bash
python process_video.py input.mp4 --consistency-mode fixed_seed
```
- Uses the **same random seed** for all frames
- **Most consistent** results - subject stays at same position/height
- Best for maintaining stable camera transformations
- **Default mode**

### 2. **Temporal Frame Blending**
```bash
python process_video.py input.mp4 --blend-strength 0.3
```
- Blends each frame with the previous processed frame
- Smooths transitions between frames
- Recommended values: `0.1` to `0.4`
  - `0.1` = subtle smoothing
  - `0.3` = balanced smoothing
  - `0.5` = heavy smoothing (may blur motion)
- Can combine with any consistency mode

### 3. **Previous Frame Context**
```bash
python process_video.py input.mp4 --use-previous-frame
```
- Feeds the previous processed frame back as additional context
- Helps the model maintain continuity
- More experimental - test to see if it helps your use case

## Recommended Combinations

### For Maximum Consistency (Static Scenes)
```bash
python process_video.py input.mp4 \
    --consistency-mode fixed_seed \
    --blend-strength 0.2 \
    --seed 42
```

### For Balanced Results (Most Use Cases)
```bash
python process_video.py input.mp4 \
    --consistency-mode fixed_seed \
    --blend-strength 0.3
```

### For Dynamic Scenes with Some Variation
```bash
python process_video.py input.mp4 \
    --consistency-mode progressive_seed \
    --blend-strength 0.2
```

### Testing on Short Clips
```bash
python process_video.py input.mp4 \
    --max-frames 50 \
    --consistency-mode fixed_seed \
    --blend-strength 0.3 \
    --keep-frames
```

## Other Consistency Tips

### 1. Reduce Guidance Scale
Lower guidance scale = more subtle changes = more consistency
```bash
--guidance-scale 0.7  # Default is 1.0
```

### 2. Skip Frames
Process fewer frames for faster testing
```bash
--skip-frames 2  # Process every other frame
```

### 3. Lower Inference Steps
Fewer steps = faster but potentially more consistent
```bash
--steps 3  # Default is 4
```

### 4. Use Consistent Seeds
Always specify a seed for reproducible results
```bash
--seed 12345
```

## Complete Example

```bash
python process_video.py my_video.mp4 \
    --output my_video_rotated.mp4 \
    --operation rotate_left_45 \
    --consistency-mode fixed_seed \
    --blend-strength 0.25 \
    --seed 42 \
    --steps 4 \
    --guidance-scale 1.0 \
    --skip-frames 1
```

## All Consistency Options

| Option | Default | Description |
|--------|---------|-------------|
| `--consistency-mode` | `fixed_seed` | `fixed_seed`, `varying_seed`, or `progressive_seed` |
| `--blend-strength` | `0.0` | 0.0 to 0.5 (temporal blending) |
| `--use-previous-frame` | Off | Use previous frame as context |
| `--seed` | `0` | Random seed |
| `--guidance-scale` | `1.0` | Lower = more subtle |
| `--steps` | `4` | Inference steps |

## Troubleshooting

**Problem**: Video still too inconsistent
- ✅ Use `--consistency-mode fixed_seed`
- ✅ Increase `--blend-strength` to 0.3-0.4
- ✅ Lower `--guidance-scale` to 0.8
- ✅ Try `--use-previous-frame`

**Problem**: Video looks too static/frozen
- ✅ Use `--consistency-mode progressive_seed`
- ✅ Reduce `--blend-strength` to 0.1-0.2
- ✅ Remove `--use-previous-frame`

**Problem**: Video has ghosting/blurring
- ✅ Reduce `--blend-strength` to 0.1 or 0
- ✅ Ensure input video is high quality

**Problem**: Subject position drifts over time
- ✅ Must use `--consistency-mode fixed_seed`
- ✅ Add `--blend-strength 0.2`
- ✅ Consider using `--use-previous-frame`


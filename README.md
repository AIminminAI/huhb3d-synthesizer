# Huhb3D-Synthesizer

Industrial-Grade Synthetic Data Generator for 6DoF Pose Estimation.

## Install

```bash
pip install huhb3d-synthesizer
```

## Quick Start

### Generate Dataset from CAD Model

```bash
# From STL file
huhb3d generate --model my_part.stl --output ./dataset --frames 500

# From STEP file (requires cadquery)
huhb3d generate --model my_part.step --output ./dataset --frames 1000 --unit mm

# Custom camera settings
huhb3d generate --model part.stl --output ./dataset --frames 200 \
    --fov 50 --radius 500 --width 1280 --height 720
```

### Apply Industrial Augmentations

```bash
# 5x augmentation with all effects
huhb3d augment --dataset ./dataset --output ./augmented --aug-per-image 5

# Custom augmentation
huhb3d augment --dataset ./dataset --output ./augmented \
    --aug-per-image 10 --seed 123
```

### Verify Dataset Quality

```bash
huhb3d verify --dataset ./dataset --verbose
```

### Package for Release

```bash
# Package for Hugging Face
huhb3d package --dataset ./dataset --output ./release --platform huggingface

# Package for both HF and Roboflow
huhb3d package --dataset ./dataset --output ./release --platform huggingface,roboflow
```

## Python API

```python
from huhb3d_synthesizer import generate_dataset, augment_dataset, verify_dataset

# Generate
generate_dataset(
    model_path="part.stl",
    output_dir="./dataset",
    num_frames=500,
    formats=["bop", "coco", "yolo"],
)

# Augment
augment_dataset(
    dataset_dir="./dataset",
    output_dir="./augmented",
    aug_per_image=5,
)

# Verify
verify_dataset(dataset_dir="./dataset", verbose=True)
```

## Output Formats

| Format | Files | Description |
|--------|-------|-------------|
| BOP | scene_camera.json, scene_gt.json | 6DoF pose estimation benchmark |
| COCO | coco_annotations.json | Instance segmentation |
| YOLO | yolo_labels/ | Object detection + segmentation |
| Depth | uint16 PNG (mm) | 16-bit depth maps, ROS 16UC1 compliant |

## Precision

- Reprojection error: 0.0144 px (sub-pixel)
- Rotation orthogonality: det(R)-1 < 0.000001
- Depth: uint16 mm, depth_scale = 1.0

## License

MIT License — Commercial use permitted.

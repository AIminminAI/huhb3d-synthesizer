"""
Huhb3D-Synthesizer: Release Packager Module
============================================
Packages dataset for Hugging Face and Roboflow.
"""

import json
import shutil
import hashlib
from pathlib import Path


def package_dataset(dataset_dir, output_dir, platform=None):
    if platform is None:
        platform = ["huggingface"]

    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    if not dataset_dir.exists():
        print(f"[ERROR] Dataset not found: {dataset_dir}")
        return False

    print("=" * 60)
    print("  Huhb3D Release Packager")
    print("=" * 60)
    print(f"  Source:   {dataset_dir}")
    print(f"  Output:   {output_dir}")
    print(f"  Platform: {platform}")

    output_dir.mkdir(parents=True, exist_ok=True)

    objects = sorted([d.name for d in dataset_dir.iterdir()
                      if d.is_dir() and (d / "depth").exists()])

    for obj in objects:
        src_obj = dataset_dir / obj
        dst_obj = output_dir / obj

        for subdir in ["rgb", "depth", "mask", "mask_instance"]:
            src_sub = src_obj / subdir
            dst_sub = dst_obj / subdir
            if src_sub.exists():
                dst_sub.mkdir(parents=True, exist_ok=True)
                for f in src_sub.iterdir():
                    if f.suffix == ".png":
                        shutil.copy2(str(f), str(dst_sub / f.name))

        for json_file in ["scene_camera.json", "scene_gt.json",
                           "coco_annotations.json", "coco_instance_annotations.json",
                           "camera_poses.json", "gt_6dof.json", "label_legend.txt"]:
            src_f = src_obj / json_file
            if src_f.exists():
                shutil.copy2(str(src_f), str(dst_obj / json_file))

        yolo_dir = src_obj / "yolo_labels"
        if yolo_dir.exists():
            shutil.copytree(str(yolo_dir), str(dst_obj / "yolo_labels"),
                            dirs_exist_ok=True)

    for f in ["dataset_metadata.json", "LICENSE", "README.md"]:
        src_f = dataset_dir / f
        if src_f.exists():
            shutil.copy2(str(src_f), str(output_dir / f))

    if "huggingface" in platform:
        _gen_hf_metadata(output_dir, objects)

    if "roboflow" in platform:
        _gen_roboflow_config(output_dir, objects)

    checksums = []
    for f in sorted(output_dir.rglob("*")):
        if f.is_file() and f.name != "checksums.sha256":
            h = hashlib.sha256(open(f, "rb").read()).hexdigest()
            rel = f.relative_to(output_dir)
            checksums.append(f"{h}  {rel}")
    with open(output_dir / "checksums.sha256", "w") as f:
        f.write("\n".join(checksums))

    total_size = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    print(f"\n  Packaged: {len(objects)} objects, {total_size/1024/1024:.1f} MB")
    print(f"  Output: {output_dir}")
    return True


def _gen_hf_metadata(output_dir, objects):
    dataset_info = {
        "description": "Huhb3D: Industrial-Grade Synthetic Dataset",
        "license": "cc-by-4.0",
        "version": "1.0.0",
        "features": {
            "rgb": {"dtype": "image", "shape": [600, 800, 3]},
            "depth": {"dtype": "image", "shape": [600, 800]},
            "mask": {"dtype": "image", "shape": [600, 800]},
        },
        "splits": {"test": {"num_examples": len(objects) * 10}},
    }
    with open(output_dir / "dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=2)


def _gen_roboflow_config(output_dir, objects):
    config = {
        "format_version": "1.0",
        "dataset_name": "Huhb3D-Synthetic",
        "classes": objects,
        "images": {"width": 800, "height": 600},
        "annotation_format": "coco",
    }
    with open(output_dir / "roboflow_config.json", "w") as f:
        json.dump(config, f, indent=2)

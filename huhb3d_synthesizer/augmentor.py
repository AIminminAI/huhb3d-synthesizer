"""
Huhb3D-Synthesizer: Industrial Augmentation Module
===================================================
Wraps augment_industrial.py as a library function.
"""

import sys
from pathlib import Path


def augment_dataset(dataset_dir, output_dir, aug_per_image=5, seed=42,
                    enable_occlusion=True, enable_photometric=True,
                    enable_depth_noise=True, enable_motion_blur=True,
                    enable_background=True):
    project_root = Path(__file__).parent.parent.parent
    augment_script = project_root / "augment_industrial.py"

    if augment_script.exists():
        sys.path.insert(0, str(project_root))
        from augment_industrial import (
            IndustrialBackgroundGenerator, OcclusionGenerator,
            PhotometricAugmentor, DepthNoiseSimulator, MotionBlurSimulator,
            augment_single_frame,
        )

        import cv2
        import numpy as np
        import json
        from PIL import Image as PILImage

        dataset_dir = Path(dataset_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        objects = sorted([d.name for d in dataset_dir.iterdir()
                          if d.is_dir() and (d / "depth").exists()])

        rng = np.random.RandomState(seed)
        bg_gen = IndustrialBackgroundGenerator(800, 600, seed=seed + 1)
        occ_gen = OcclusionGenerator(seed=seed + 2)
        photo_aug = PhotometricAugmentor(seed=seed + 3)
        depth_noise = DepthNoiseSimulator(seed=seed + 4)
        blur_sim = MotionBlurSimulator(seed=seed + 5)

        total = 0
        for obj in objects:
            obj_dir = dataset_dir / obj
            out_obj_dir = output_dir / obj

            rgb_files = sorted((obj_dir / "rgb").glob("frame_*.png"))
            for rf in rgb_files:
                frame_id = rf.stem.replace("frame_", "")
                depth_path = obj_dir / "depth" / f"depth_{frame_id}.png"
                mask_path = obj_dir / "mask" / f"mask_{frame_id}.png"
                inst_path = obj_dir / "mask_instance" / f"instance_{frame_id}.png"

                if not depth_path.exists() or not mask_path.exists():
                    continue

                rgb = cv2.imread(str(rf))
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                mask_instance = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED) if inst_path.exists() else None

                if rgb is None or depth is None or mask is None:
                    continue

                for aug_i in range(aug_per_image):
                    aug_rgb, aug_depth, aug_mask, aug_mask_inst, aug_meta = augment_single_frame(
                        rgb, depth, mask, mask_instance,
                        bg_gen, occ_gen, photo_aug, depth_noise, blur_sim,
                        rng, aug_i,
                    )

                    aug_suffix = f"{frame_id}_aug{aug_i:03d}"

                    for subdir in ["rgb", "depth", "mask", "mask_instance"]:
                        (out_obj_dir / subdir).mkdir(parents=True, exist_ok=True)

                    cv2.imwrite(str(out_obj_dir / "rgb" / f"frame_{aug_suffix}.png"), aug_rgb)

                    if aug_depth.dtype == np.uint16:
                        pil_img = PILImage.fromarray(aug_depth, mode='I;16')
                    else:
                        pil_img = PILImage.fromarray(aug_depth.astype(np.uint16), mode='I;16')
                    pil_img.save(str(out_obj_dir / "depth" / f"depth_{aug_suffix}.png"))

                    cv2.imwrite(str(out_obj_dir / "mask" / f"mask_{aug_suffix}.png"), aug_mask)
                    if aug_mask_inst is not None:
                        cv2.imwrite(str(out_obj_dir / "mask_instance" / f"instance_{aug_suffix}.png"), aug_mask_inst)

                    total += 1

            for json_file in ["scene_camera.json", "scene_gt.json"]:
                src = obj_dir / json_file
                if src.exists():
                    import shutil
                    shutil.copy2(str(src), str(out_obj_dir / json_file))

        print(f"Augmented: {total} images -> {output_dir}")
        return True
    else:
        print(f"[ERROR] augment_industrial.py not found at {augment_script}")
        return False

"""
Huhb3D-Synthesizer: Dataset Verification Module
================================================
Runs quality checks on generated datasets.
"""

import cv2
import numpy as np
import json
from pathlib import Path


def verify_dataset(dataset_dir, checks=None, verbose=False):
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset not found: {dataset_dir}")
        return False

    if checks == "all" or checks is None:
        checks = ["bop", "depth", "mask", "intrinsics", "completeness"]

    objects = sorted([d.name for d in dataset_dir.iterdir()
                      if d.is_dir() and (d / "depth").exists()])

    print("=" * 60)
    print("  Huhb3D Dataset Verification")
    print("=" * 60)
    print(f"  Dataset: {dataset_dir}")
    print(f"  Objects: {len(objects)}")
    print(f"  Checks:  {checks}")

    passed = 0
    failed = 0

    for obj in objects:
        obj_dir = dataset_dir / obj

        if "bop" in checks:
            sc = obj_dir / "scene_camera.json"
            sg = obj_dir / "scene_gt.json"
            if sc.exists() and sg.exists():
                passed += 1
                if verbose:
                    print(f"  [OK] {obj}: BOP files present")
            else:
                failed += 1
                print(f"  [FAIL] {obj}: BOP files missing")

        if "depth" in checks:
            depth_dir = obj_dir / "depth"
            if depth_dir.exists():
                dp = next(depth_dir.glob("depth_*.png"), None)
                if dp:
                    d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                    if d is not None and d.dtype == np.uint16:
                        passed += 1
                        if verbose:
                            nz = d[d > 0]
                            print(f"  [OK] {obj}: depth uint16, range=[{nz.min() if len(nz) else 0},{nz.max() if len(nz) else 0}]")
                    else:
                        failed += 1
                        print(f"  [FAIL] {obj}: depth not uint16")
                else:
                    failed += 1
            else:
                failed += 1

        if "mask" in checks:
            mask_dir = obj_dir / "mask"
            if mask_dir.exists() and len(list(mask_dir.glob("mask_*.png"))) > 0:
                passed += 1
            else:
                failed += 1

        if "intrinsics" in checks:
            sc = obj_dir / "scene_camera.json"
            if sc.exists():
                with open(sc) as f:
                    data = json.load(f)
                first = list(data.values())[0]
                K = np.array(first["cam_K"]).reshape(3, 3)
                if abs(K[0, 0] - K[1, 1]) < 0.01 and abs(K[0, 2] - 400) < 1:
                    passed += 1
                else:
                    failed += 1
                    print(f"  [FAIL] {obj}: intrinsics anomaly")

        if "completeness" in checks:
            rgb_count = len(list((obj_dir / "rgb").glob("*.png"))) if (obj_dir / "rgb").exists() else 0
            depth_count = len(list((obj_dir / "depth").glob("*.png"))) if (obj_dir / "depth").exists() else 0
            mask_count = len(list((obj_dir / "mask").glob("*.png"))) if (obj_dir / "mask").exists() else 0
            if rgb_count > 0 and rgb_count == depth_count == mask_count:
                passed += 1
            else:
                failed += 1
                print(f"  [FAIL] {obj}: rgb={rgb_count} depth={depth_count} mask={mask_count}")

    total = passed + failed
    print(f"\n  Result: {passed}/{total} checks passed")
    if failed == 0:
        print("  VERDICT: ALL CHECKS PASSED")
    else:
        print(f"  VERDICT: {failed} checks failed")
    return failed == 0

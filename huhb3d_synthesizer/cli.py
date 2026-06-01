"""
Huhb3D-Synthesizer CLI
======================
Industrial-Grade Synthetic Data Generator for 6DoF Pose Estimation.

Commands:
  huhb3d generate   - Generate synthetic dataset from CAD models
  huhb3d augment    - Apply industrial augmentations (occlusion, noise, etc.)
  huhb3d verify     - Verify dataset quality and format compliance
  huhb3d package    - Package dataset for release (HF/Roboflow)
"""

import argparse
import json
import sys
import os
from pathlib import Path


def cmd_generate(args):
    from huhb3d_synthesizer.generator import generate_dataset
    generate_dataset(
        model_path=args.model,
        output_dir=args.output,
        num_frames=args.frames,
        image_width=args.width,
        image_height=args.height,
        camera_radius=args.radius,
        fov=args.fov,
        model_unit=args.unit,
        formats=args.formats.split(","),
        seed=args.seed,
    )


def cmd_augment(args):
    from huhb3d_synthesizer.augmentor import augment_dataset
    augment_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        aug_per_image=args.aug_per_image,
        seed=args.seed,
        enable_occlusion=args.occlusion,
        enable_photometric=args.photometric,
        enable_depth_noise=args.depth_noise,
        enable_motion_blur=args.blur,
        enable_background=args.background,
    )


def cmd_verify(args):
    from huhb3d_synthesizer.verifier import verify_dataset
    verify_dataset(
        dataset_dir=args.dataset,
        checks=args.checks.split(",") if args.checks and args.checks != "all" else None,
        verbose=args.verbose,
    )


def cmd_package(args):
    from huhb3d_synthesizer.packager import package_dataset
    package_dataset(
        dataset_dir=args.dataset,
        output_dir=args.output,
        platform=args.platform.split(","),
    )


def main():
    parser = argparse.ArgumentParser(
        prog="huhb3d",
        description="Huhb3D-Synthesizer: Industrial-Grade Synthetic Data Generator",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    gen_parser = subparsers.add_parser("generate", help="Generate synthetic dataset")
    gen_parser.add_argument("--model", required=True, help="Path to CAD model (STEP/STL/OBJ)")
    gen_parser.add_argument("--output", default="./output", help="Output directory")
    gen_parser.add_argument("--frames", type=int, default=100, help="Number of frames")
    gen_parser.add_argument("--width", type=int, default=800, help="Image width")
    gen_parser.add_argument("--height", type=int, default=600, help="Image height")
    gen_parser.add_argument("--radius", type=float, default=None, help="Camera radius (mm)")
    gen_parser.add_argument("--fov", type=float, default=45.0, help="Field of view (deg)")
    gen_parser.add_argument("--unit", default="mm", choices=["mm", "cm", "m", "inch"])
    gen_parser.add_argument("--formats", default="bop,coco,yolo", help="Output formats")
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.set_defaults(func=cmd_generate)

    aug_parser = subparsers.add_parser("augment", help="Apply industrial augmentations")
    aug_parser.add_argument("--dataset", required=True, help="Source dataset directory")
    aug_parser.add_argument("--output", default="./augmented", help="Output directory")
    aug_parser.add_argument("--aug-per-image", type=int, default=5)
    aug_parser.add_argument("--seed", type=int, default=42)
    aug_parser.add_argument("--occlusion", action="store_true", default=True)
    aug_parser.add_argument("--photometric", action="store_true", default=True)
    aug_parser.add_argument("--depth-noise", action="store_true", default=True)
    aug_parser.add_argument("--blur", action="store_true", default=True)
    aug_parser.add_argument("--background", action="store_true", default=True)
    aug_parser.set_defaults(func=cmd_augment)

    ver_parser = subparsers.add_parser("verify", help="Verify dataset quality")
    ver_parser.add_argument("--dataset", required=True, help="Dataset directory")
    ver_parser.add_argument("--checks", default="all", help="Checks to run (comma-separated)")
    ver_parser.add_argument("--verbose", action="store_true")
    ver_parser.set_defaults(func=cmd_verify)

    pkg_parser = subparsers.add_parser("package", help="Package for release")
    pkg_parser.add_argument("--dataset", required=True, help="Dataset directory")
    pkg_parser.add_argument("--output", default="./release", help="Output directory")
    pkg_parser.add_argument("--platform", default="huggingface,roboflow")
    pkg_parser.set_defaults(func=cmd_package)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

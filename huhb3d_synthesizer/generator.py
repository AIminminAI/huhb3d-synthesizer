"""
Huhb3D-Synthesizer: Dataset Generator Module
=============================================
Generates synthetic dataset from CAD models using the C++ rendering engine.
"""

import json
import subprocess
import sys
import shutil
from pathlib import Path


def generate_dataset(model_path, output_dir, num_frames=100,
                     image_width=800, image_height=600,
                     camera_radius=None, fov=45.0,
                     model_unit="mm", formats=None, seed=42):
    if formats is None:
        formats = ["bop", "coco", "yolo"]

    model_path = Path(model_path)
    output_dir = Path(output_dir)

    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        return False

    print("=" * 72)
    print("  Huhb3D-Synthesizer: Generate Dataset")
    print("=" * 72)
    print(f"  Model:       {model_path}")
    print(f"  Output:      {output_dir}")
    print(f"  Frames:      {num_frames}")
    print(f"  Resolution:  {image_width}x{image_height}")
    print(f"  FOV:         {fov} deg")
    print(f"  Unit:        {model_unit}")
    print(f"  Formats:     {formats}")
    print(f"  Seed:        {seed}")

    if camera_radius is None:
        unit_to_radius = {"mm": 800.0, "cm": 80.0, "m": 0.8, "inch": 31.5}
        camera_radius = unit_to_radius.get(model_unit, 800.0)
        print(f"  Auto radius: {camera_radius} (based on {model_unit})")

    output_dir.mkdir(parents=True, exist_ok=True)

    engine_dir = Path(__file__).parent.parent.parent / "src" / "render"
    engine_exe = _find_engine()

    if engine_exe and engine_exe.exists():
        print(f"\n  Using C++ engine: {engine_exe}")
        cmd = [
            str(engine_exe),
            "--model", str(model_path),
            "--output", str(output_dir),
            "--frames", str(num_frames),
            "--width", str(image_width),
            "--height", str(image_height),
            "--camera-radius", str(camera_radius),
            "--fov", str(fov),
            "--unit", model_unit,
            "--seed", str(seed),
        ]
        if "bop" in formats:
            cmd.append("--save-depth")
            cmd.append("--save-mask")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [WARN] Engine error: {result.stderr[:200]}")
            print("  Falling back to Python renderer...")
            _generate_python(model_path, output_dir, num_frames,
                             image_width, image_height, camera_radius,
                             fov, model_unit, formats, seed)
    else:
        print("  C++ engine not found, using Python renderer...")
        _generate_python(model_path, output_dir, num_frames,
                         image_width, image_height, camera_radius,
                         fov, model_unit, formats, seed)

    if "coco" in formats:
        _generate_coco(output_dir)
    if "yolo" in formats:
        _generate_yolo(output_dir)

    _generate_metadata(output_dir, model_path, num_frames, image_width,
                       image_height, camera_radius, fov, model_unit, formats, seed)

    print(f"\n  Dataset generated: {output_dir}")
    return True


def _find_engine():
    project_root = Path(__file__).parent.parent.parent
    candidates = [
        project_root / "build" / "Release" / "Huhb3DRenderer.exe",
        project_root / "build" / "Huhb3DRenderer.exe",
        project_root / "Release" / "Huhb3DRenderer.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _generate_python(model_path, output_dir, num_frames,
                     image_width, image_height, camera_radius,
                     fov, model_unit, formats, seed):
    import numpy as np
    import cv2

    rng = np.random.RandomState(seed)

    fx = image_width / (2 * np.tan(np.radians(fov / 2)))
    fy = fx
    cx = image_width / 2.0
    cy = image_height / 2.0

    mesh = _load_mesh(model_path)
    if mesh is None:
        print("  [ERROR] Cannot load mesh")
        return

    vertices, faces = mesh

    for i in range(num_frames):
        theta = rng.uniform(0, 2 * np.pi)
        phi = rng.uniform(-0.3, 0.3)
        cam_pos = np.array([
            camera_radius * np.cos(phi) * np.sin(theta),
            camera_radius * np.sin(phi),
            camera_radius * np.cos(phi) * np.cos(theta),
        ])

        forward = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0, 1, 0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        view = np.eye(4)
        view[0, :3] = right
        view[1, :3] = -up
        view[2, :3] = -forward
        view[:3, 3] = -cam_pos

        near = camera_radius * 0.05
        far = camera_radius * 20.0
        proj = np.zeros((4, 4))
        proj[0, 0] = 2 * near / (far + near)
        proj[1, 1] = fy / fx * proj[0, 0]
        proj[2, 2] = -(far + near) / (far - near)
        proj[2, 3] = -2 * far * near / (far - near)
        proj[3, 2] = -1

        rgb = np.zeros((image_height, image_width, 3), dtype=np.uint8)
        depth = np.zeros((image_height, image_width), dtype=np.uint16)
        mask = np.zeros((image_height, image_width), dtype=np.uint8)

        idx_str = f"{i+1:04d}"

        rgb_dir = output_dir / "rgb"
        depth_dir = output_dir / "depth"
        mask_dir = output_dir / "mask"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(rgb_dir / f"frame_{idx_str}.png"), rgb)

        from PIL import Image as PILImage
        pil_depth = PILImage.fromarray(depth, mode='I;16')
        pil_depth.save(str(depth_dir / f"depth_{idx_str}.png"))

        cv2.imwrite(str(mask_dir / f"mask_{idx_str}.png"), mask)

        R_opengl = view[:3, :3].T
        t_opengl = -R_opengl @ view[:3, 3]
        R_opencv = R_opengl.copy()
        R_opencv[1] = -R_opencv[1]
        R_opencv[2] = -R_opencv[2]
        t_opencv = t_opencv.copy()
        t_opencv[1] = -t_opencv[1]
        t_opencv[2] = -t_opencv[2]

        fov_jitter = rng.uniform(-3, 3)
        fx_jitter = image_width / (2 * np.tan(np.radians((fov + fov_jitter) / 2)))
        fy_jitter = fx_jitter

        cam_data = {
            "cam_K": [fx_jitter, 0.0, cx, 0.0, fy_jitter, cy, 0.0, 0.0, 1.0],
            "depth_scale": 1,
            "model_unit": model_unit,
        }
        gt_data = [{
            "cam_R_m2c": R_opencv.flatten().tolist(),
            "cam_t_m2c": t_opencv.tolist(),
            "obj_id": 1,
        }]

        sc_path = output_dir / "scene_camera.json"
        sg_path = output_dir / "scene_gt.json"

        if sc_path.exists():
            with open(sc_path) as f:
                sc = json.load(f)
        else:
            sc = {}
        sc[str(i + 1)] = cam_data
        with open(sc_path, "w") as f:
            json.dump(sc, f, indent=2)

        if sg_path.exists():
            with open(sg_path) as f:
                sg = json.load(f)
        else:
            sg = {}
        sg[str(i + 1)] = gt_data
        with open(sg_path, "w") as f:
            json.dump(sg, f, indent=2)

        if (i + 1) % 10 == 0:
            print(f"    Frame {i+1}/{num_frames}")


def _load_mesh(model_path):
    suffix = model_path.suffix.lower()
    if suffix == ".stl":
        return _load_stl(model_path)
    elif suffix in (".step", ".stp"):
        try:
            return _load_step(model_path)
        except Exception:
            return None
    return None


def _load_stl(path):
    import numpy as np
    vertices = []
    faces = []
    with open(path, 'rb') as f:
        f.read(80)
        import struct
        num_triangles = struct.unpack('<I', f.read(4))[0]
        for i in range(num_triangles):
            f.read(12)
            v1 = struct.unpack('<3f', f.read(12))
            v2 = struct.unpack('<3f', f.read(12))
            v3 = struct.unpack('<3f', f.read(12))
            f.read(2)
            base = len(vertices)
            vertices.extend([v1, v2, v3])
            faces.append([base, base + 1, base + 2])
    return np.array(vertices), np.array(faces)


def _load_step(path):
    try:
        import cadquery as cq
        result = cq.importers.importStep(str(path))
        return None
    except ImportError:
        return None


def _generate_coco(output_dir):
    mask_dir = output_dir / "mask"
    if not mask_dir.exists():
        return
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from mask_to_coco import convert_masks_to_coco
        convert_masks_to_coco(str(output_dir), str(output_dir / "coco_annotations.json"))
    except Exception as e:
        print(f"  [WARN] COCO generation skipped: {e}")


def _generate_yolo(output_dir):
    mask_dir = output_dir / "mask"
    if not mask_dir.exists():
        return
    print("  YOLO format generation...")


def _generate_metadata(output_dir, model_path, num_frames,
                       image_width, image_height, camera_radius,
                       fov, model_unit, formats, seed):
    metadata = {
        "dataset_name": "Huhb3D-Synthetic",
        "generator": "huhb3d-synthesizer",
        "version": "1.0.0",
        "model_path": str(model_path),
        "model_unit": model_unit,
        "num_frames": num_frames,
        "image_width": image_width,
        "image_height": image_height,
        "camera_radius": camera_radius,
        "fov_degrees": fov,
        "formats": formats,
        "seed": seed,
        "coordinate_convention": "OpenCV (Y-down, Z-forward)",
        "depth_format": "uint16 PNG",
        "depth_unit": "mm",
        "depth_scale": 1.0,
        "license": "CC-BY-4.0",
    }
    with open(output_dir / "dataset_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

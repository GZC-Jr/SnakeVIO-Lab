#!/usr/bin/env python3
"""Read-only image/geometry projection check using isolated OpenUSD, no Kit launch."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import inside, write_json
from snake_vio.sensors.projection_check import check_red_cube

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--usd-pythonpath", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(inside(args.usd_pythonpath)))
    from pxr import Usd, UsdGeom
    import numpy as np
    from PIL import Image
    path = inside(args.rollout)
    report = json.loads((path / "render_check.json").read_text())
    stage = Usd.Stage.Open(str(path / "render_scene.usda"))
    cube = UsdGeom.Cube(stage.GetPrimAtPath("/World/Room/Object_0"))
    matrix = np.asarray(UsdGeom.Xformable(cube).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T
    with Image.open(path / "camera.png") as image:
        rgb = np.array(image)
    result = check_red_cube(rgb, report["intrinsics"], report["T_world_camera_optical"], matrix, cube.GetSizeAttr().Get())
    write_json(path / "projection_validation.json", result)
    print(json.dumps(result, indent=2))

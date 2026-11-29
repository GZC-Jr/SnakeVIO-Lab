#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import CODE, inside, load_yaml, write_json
from snake_vio.simulation.model_audit import audit_urdf, audit_usd, compare_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--usd-pythonpath", type=Path)
    args = parser.parse_args()
    if args.usd_pythonpath:
        sys.path.insert(0, str(inside(args.usd_pythonpath)))
    asset = CODE / "assets/robots/snake_robot"
    report = {"urdf": audit_urdf(asset)}
    report["usd"] = audit_usd(asset / "urdf/snake_robot/snake_robot.usd")
    controller_names = load_yaml(asset / "config/joint_names_snake_robot.yaml")["controller_joint_names"]
    report["comparison"] = compare_models(report["urdf"], report["usd"], controller_names)
    write_json(inside(args.output), report)
    print({"links": report["urdf"]["link_count"], "joints": report["urdf"]["joint_counts"],
           "usd_bodies": len(report["usd"]["bodies"]), "usd_joints": len(report["usd"]["joints"]),
           "unresolved": report["usd"]["unresolved"], "issues": report["urdf"]["issues"]})

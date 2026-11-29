#!/usr/bin/env python3
"""A -> B -> C -> independent repeat -> archive. A failed stage stops the chain."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import uuid
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import CODE, inside

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accept-eula", action="store_true", required=True)
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--dataset-id", default=f"s01_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    args = parser.parse_args()
    task = inside(os.environ["SNAKE_TASK_ROOT"])
    batch = uuid.uuid4().hex[:8]
    def run(script, *options):
        subprocess.run([sys.executable, "-B", str(CODE / "scripts" / script), *map(str, options)], check=True)
    def capture(label, mode, duration=None, previous_render=None, previous_smoke=None):
        pointer = task / f"batch_{batch}_{label}.txt"
        options = ["--mode", mode, "--gpu", args.gpu, "--timeout-s", args.timeout_s, "--accept-eula", "--last-output-file", pointer]
        if label == "formal":
            options += ["--sequence", CODE / "configs/sequences/S01_formal.yaml"]
        if duration is not None:
            options += ["--duration-s", duration]
        if previous_render:
            options += ["--previous-render", previous_render]
        if previous_smoke:
            options += ["--previous-smoke", previous_smoke]
        run("run_capture.py", *options)
        output = Path(pointer.read_text().strip())
        if mode == "collect":
            run("validate_rollout.py", output, "--report", output / "validation.json")
        return output
    render = capture("render", "render-smoke")
    smoke = capture("smoke", "collect", 10, previous_render=render)
    formal = capture("formal", "collect", 60, previous_render=render, previous_smoke=smoke)
    repeat = capture("repeat", "collect", 10, previous_render=render)
    run("export_dataset.py", formal, "--repeat-rollout", repeat, "--dataset-id", args.dataset_id)

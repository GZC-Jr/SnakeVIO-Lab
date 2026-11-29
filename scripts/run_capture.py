#!/usr/bin/env python3
"""Bounded launch with immutable IDs. Does not synthesize sensor samples on failure."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import CODE, WORKSPACE, inside, load_sequence, new_output, write_json
from snake_vio.recording.provenance import snapshot

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["render-smoke", "collect"], required=True)
    parser.add_argument("--sequence", type=Path, default=CODE / "configs/sequences/S01_smoke.yaml")
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--accept-eula", action="store_true", help="Use only after personally accepting the NVIDIA Omniverse EULA")
    parser.add_argument("--previous-smoke", type=Path)
    parser.add_argument("--previous-render", type=Path)
    parser.add_argument("--previous-formal", type=Path)
    parser.add_argument("--last-output-file", type=Path)
    args = parser.parse_args()
    if not args.accept_eula:
        parser.error("Pass --accept-eula only after accepting NVIDIA's EULA")
    config = load_sequence(inside(args.sequence, CODE))
    duration = args.duration_s if args.duration_s is not None else config["duration_s"]
    if args.mode == "collect":
        if not args.previous_render:
            parser.error("Collection requires a successful --previous-render rollout")
        render = inside(args.previous_render, WORKSPACE / "outputs/rollouts")
        render_status = json.loads((render / "status.json").read_text())
        render_process = json.loads((render / "process.json").read_text())
        if render_status.get("state") != "render_verified" or render_process.get("returncode") != 0:
            parser.error("Previous single-camera rendering did not pass")
    if args.mode == "collect" and duration > 10:
        if not args.previous_smoke:
            parser.error("Captures longer than 10s require --previous-smoke")
        previous = inside(args.previous_smoke, WORKSPACE / "outputs/rollouts")
        validation = json.loads((previous / "validation.json").read_text())
        if not validation.get("passed") or validation.get("duration_s", 0) < 10:
            parser.error("Previous >=10s smoke must pass validation first")
    if args.mode == "collect" and config["purpose"] == "joint_motion_validation":
        if not args.previous_formal:
            parser.error("Optional motion validation requires a successful --previous-formal >=60s sequence")
        previous = inside(args.previous_formal, WORKSPACE / "outputs/rollouts")
        validation = json.loads((previous / "validation.json").read_text())
        if not validation.get("passed") or validation.get("duration_s", 0) < 60:
            parser.error("Formal static capture must validate before motion")
    output = new_output("render_smoke" if args.mode == "render-smoke" else "S01")
    if args.last_output_file:
        inside(args.last_output_file, WORKSPACE / "scratch").write_text(str(output) + "\n")
    source = snapshot(output)
    write_json(output / "launch.json", {"argv": sys.argv, "git_commit": source["git_commit"],
                                       "explicit_eula_flag": True, "wall_timeout_s": args.timeout_s})
    write_json(output / "status.json", {"state": "starting", "mode": args.mode})
    command = ["bash", str(CODE / "environments/isaac_sim/run.sh"), str(CODE / "scripts/capture_s01.py"),
               "--mode", args.mode, "--output", str(output), "--sequence", str(inside(args.sequence, CODE)), "--gpu", str(args.gpu)]
    if args.duration_s is not None:
        command += ["--duration-s", str(args.duration_s)]
    environment = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", SNAKE_RUN_CWD=os.environ["SNAKE_TASK_ROOT"])
    started = time.monotonic()
    with (output / "stdout.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True)
        try:
            returncode = process.wait(timeout=args.timeout_s)
            timeout = False
        except subprocess.TimeoutExpired:
            timeout = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            returncode = process.returncode
    write_json(output / "process.json", {"returncode": returncode, "timed_out": timeout,
                                        "wall_duration_s": time.monotonic() - started})
    status = json.loads((output / "status.json").read_text())
    expected_state = "render_verified" if args.mode == "render-smoke" else "captured"
    failed = returncode != 0 or timeout or status.get("state") != expected_state
    if failed:
        status.update(state="failed", returncode=returncode, timed_out=timeout)
        write_json(output / "status.json", status)
    print(output, flush=True)
    sys.exit(1 if failed else 0)

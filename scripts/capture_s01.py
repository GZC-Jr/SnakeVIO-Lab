#!/usr/bin/env python3
"""Internal standalone entry; run_capture.py supplies logs, watchdog and provenance."""
import argparse
from pathlib import Path
import sys
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import CODE, inside, load_sequence, write_json, write_yaml

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["render-smoke", "collect"], required=True)
    parser.add_argument("--sequence", type=Path, default=CODE / "configs/sequences/S01_smoke.yaml")
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    output = inside(args.output)
    config = load_sequence(args.sequence)
    if args.duration_s is not None:
        config["duration_s"] = args.duration_s
    if args.gpu is not None:
        config["simulation"]["gpu_index"] = args.gpu
    write_yaml(output / "capture_config.yaml", config)
    app = None
    try:
        from snake_vio.simulation.app import start_app, render_smoke
        app = start_app(config["simulation"], output)
        write_json(output / "status.json", {"state": "app_started", "mode": args.mode})
        if args.mode == "render-smoke":
            result = render_smoke(config, output)
            state = "render_verified"
        else:
            from snake_vio.recording.capture import collect
            result = collect(config, output)
            state = "captured"
        write_json(output / "status.json", {"state": state, "mode": args.mode, "result": result})
    except BaseException as exc:
        write_json(output / "status.json", {"state": "failed", "mode": args.mode, "error": repr(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        if app is not None:
            from snake_vio.sensors.rig import release_cameras
            from isaacsim.core.api import World
            import gc
            release_cameras()
            World.clear_instance()
            gc.collect()
            app.close()

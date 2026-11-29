#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import inside, write_json
from snake_vio.simulation.diagnostics import inspect_environment

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect_environment()
    write_json(inside(args.output), result)
    print(json.dumps({"python": result["python"], "glibc": result["glibc"],
                      "vulkan": [{k: v for k, v in d.items() if k != "extensions"}
                                 for d in result["vulkan"].get("devices", [])]}, indent=2))

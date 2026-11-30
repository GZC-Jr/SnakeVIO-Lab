#!/usr/bin/env python3
"""Child entry; use run_newton_capture.py to allocate and supervise raw rollouts."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from snake_vio.common.io import load_yaml, inside
from snake_vio.recording.newton_capture import capture

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = inside(args.output)
    capture(load_yaml(output / 'capture_config.yaml'), output)

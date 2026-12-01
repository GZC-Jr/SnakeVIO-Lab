#!/usr/bin/env python3
"""Render a recorded Newton rollout as two observer and two stereo views."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.simulation.replay import main

if __name__ == "__main__":
    sys.exit(main())

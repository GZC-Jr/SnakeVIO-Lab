#!/usr/bin/env python3
"""Generate real sensor data through the unified supervised capture pipeline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from snake_vio.recording.capture_cli import main

if __name__=='__main__':
    sys.exit(main())

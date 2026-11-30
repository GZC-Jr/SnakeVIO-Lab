#!/usr/bin/env python3
"""Produce a frozen dataset from validated real formal/repeat rollouts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from snake_vio.datasets.export import main

if __name__=='__main__':
    sys.exit(main())

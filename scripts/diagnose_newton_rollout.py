#!/usr/bin/env python3
"""Offline scientific plots; requires NumPy/SciPy/Pillow/Matplotlib, no simulation SDK."""
import argparse,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from snake_vio.common.io import WORKSPACE, inside
from snake_vio.simulation.newton_diagnostics import diagnose

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('rollout',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=inside(args.output,WORKSPACE/'outputs/reports')
    print(json.dumps(diagnose(inside(args.rollout),output),indent=2))

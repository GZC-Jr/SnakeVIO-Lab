#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from snake_vio.common.io import inside, write_json

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from snake_vio.simulation.newton_environment import environment
    from snake_vio.simulation.newton_smoke import run
    output = inside(args.output)
    environment(output)
    result = run(output)
    write_json(output / 'status.json', {'state':'environment_passed','result':result['status']})

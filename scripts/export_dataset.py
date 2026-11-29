#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.datasets.export import export_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--repeat-rollout", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--task-root", type=Path, default=os.environ.get("SNAKE_TASK_ROOT"), required="SNAKE_TASK_ROOT" not in os.environ)
    args = parser.parse_args()
    print(export_dataset(args.rollout, args.repeat_rollout, args.dataset_id, args.task_root))

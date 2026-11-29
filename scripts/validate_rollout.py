#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snake_vio.common.io import WORKSPACE, inside, write_json
from snake_vio.datasets.validation import validate_sequence

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate_sequence(inside(args.rollout))
    if args.report:
        report = inside(args.report)
        if report.is_relative_to(WORKSPACE / "data/datasets"):
            parser.error("Formal datasets are immutable; write reports to outputs or scratch")
        write_json(report, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(0 if result["passed"] else 1)

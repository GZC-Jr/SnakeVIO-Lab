"""Workspace paths, immutable output IDs and configuration loading."""
import json
from datetime import datetime, timezone
from pathlib import Path
import uuid

CODE = Path(__file__).resolve().parents[3]
WORKSPACE = CODE.parent


def inside(path, root=WORKSPACE):
    result = Path(path).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes allowed root: {result}")
    return result


def rollout_path(path):
    """Accept live or archived rollout inputs without permitting unrelated folders."""
    result = inside(path, WORKSPACE / 'outputs')
    parts = result.relative_to((WORKSPACE / 'outputs').resolve()).parts
    live = len(parts) >= 2 and parts[0] == 'rollouts'
    archived = (len(parts) >= 3 and parts[0].startswith('delivery_')
                and parts[1] == 'rollouts')
    if not (live or archived):
        raise ValueError(f'Expected a live or archived rollout: {result}')
    return result


def new_output(label, root=None):
    name = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{label}_{uuid.uuid4().hex[:6]}"
    root = inside(root or WORKSPACE / "outputs/rollouts", WORKSPACE / "outputs/rollouts")
    path = inside(root / name, root)
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    inside(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def write_yaml(path, value):
    import yaml
    inside(path).write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def load_sequence(path):
    config = load_yaml(inside(path, CODE))
    for category in ("robot", "sensors", "simulation", "motion", "scene"):
        config[category] = load_yaml(inside(CODE / config[category], CODE))
    return config

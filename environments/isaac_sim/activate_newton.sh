#!/usr/bin/env bash
# Source after selecting SNAKE_NEWTON_TASK_ROOT and SNAKE_NEWTON_GPU.
# Validate and activate the retained environment; never install packages.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'Use: source environments/isaac_sim/activate_newton.sh' >&2
  exit 2
fi

snake_newton_activate_retained() {
  local definition_dir workspace profile environment_root python
  definition_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return
  workspace="$(cd -- "$definition_dir/../../.." && pwd -P)" || return
  profile="$definition_dir/newton_environment_profile.json"
  if [[ -z "${SNAKE_NEWTON_TASK_ROOT:-}" || -z "${SNAKE_NEWTON_GPU:-}" ]]; then
    echo 'Set SNAKE_NEWTON_TASK_ROOT to a workspace/scratch task and SNAKE_NEWTON_GPU to one GPU UUID/index (-1 for CPU-only inspection).' >&2
    return 2
  fi
  environment_root="$(python3 -B - "$workspace" "$profile" <<'PY'
import json
from pathlib import Path
import sys
workspace = Path(sys.argv[1]).resolve()
profile = json.loads(Path(sys.argv[2]).read_text())
root = (workspace / profile['workspace_relative_root']).resolve(strict=True)
if not root.is_relative_to(workspace):
    raise RuntimeError('Retained environment must resolve inside the workspace')
print(root)
PY
  )" || return
  python="$environment_root/venv/bin/python"
  "$python" -B - "$profile" "$definition_dir" "$environment_root" <<'PY'
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
profile = json.loads(Path(sys.argv[1]).read_text())
definition_dir, root = Path(sys.argv[2]), Path(sys.argv[3])
lock = json.loads((definition_dir / profile['version_manifest']).read_text())
if Path(sys.prefix).resolve() != root / 'venv' or platform.python_version() != lock['python']:
    raise RuntimeError('Retained Python differs from the validated environment')
for name in ('torch', 'torchvision', 'newton', 'mujoco', 'mujoco-warp', 'warp-lang', 'newton-usd-schemas', 'usd-exchange'):
    if metadata.version(name) != lock[name]:
        raise RuntimeError(f'{name} differs from the validated version {lock[name]}')
try:
    metadata.version('usd-core')
except metadata.PackageNotFoundError:
    pass
else:
    raise RuntimeError('Conflicting USD provider usd-core is installed')
source = (root / profile['source_relative_path']).resolve(strict=True)
if Path(importlib.util.find_spec('isaaclab').origin).resolve().parents[3] != source:
    raise RuntimeError('Isaac Lab editable source differs from the retained source')
if subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip() != lock['isaaclab_commit']:
    raise RuntimeError('Isaac Lab source commit differs from the validated version')
if subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True):
    raise RuntimeError('Retained Isaac Lab source contains local changes')
PY
  if [[ $? -ne 0 ]]; then return 2; fi
  export SNAKE_NEWTON_PYTHON="$python"
  export SNAKE_NEWTON_ENVIRONMENT_ID=snakevio-isaaclab3-newton-v1
  export SNAKE_NEWTON_ENVIRONMENT_PROFILE="$profile"
  source "$definition_dir/newton_runtime.sh" || return
  source "$environment_root/venv/bin/activate"
}

snake_newton_activate_retained
snake_newton_activation_status=$?
unset -f snake_newton_activate_retained
return "$snake_newton_activation_status"

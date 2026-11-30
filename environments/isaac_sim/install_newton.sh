#!/usr/bin/env bash
# Rebuild into a NEW scratch task only. Reuse an existing verified interpreter without running this installer.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/newton_runtime.sh"
: "${SNAKE_NEWTON_BASE_PYTHON:?Point to an existing Python 3.12.12 for creating the new venv}"
if [[ -e "$SNAKE_NEWTON_TASK_ROOT/venv" || -e "$SNAKE_NEWTON_TASK_ROOT/IsaacLab" ]]; then
  echo 'Refusing to overwrite an existing environment or source checkout' >&2; exit 2
fi
exec > >(tee "$SNAKE_NEWTON_TASK_ROOT/logs/install.log") 2>&1
"$SNAKE_NEWTON_BASE_PYTHON" -B -c 'import platform; assert platform.python_version()=="3.12.12"'
"$SNAKE_NEWTON_BASE_PYTHON" -B -m venv "$SNAKE_NEWTON_TASK_ROOT/venv"
if [[ "$SNAKE_NEWTON_PYTHON" != "$SNAKE_NEWTON_TASK_ROOT/venv/bin/python" ]]; then
  echo 'Set SNAKE_NEWTON_PYTHON to the new task venv/bin/python' >&2; exit 2
fi
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$SNAKE_NEWTON_TASK_ROOT/IsaacLab"
newton_commit="$(git -C "$SNAKE_NEWTON_TASK_ROOT/IsaacLab" rev-parse HEAD)"
[[ "$newton_commit" == e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4 ]]
"$SNAKE_NEWTON_PYTHON" -B - <<'PY'
import os
from pathlib import Path
root=Path(os.environ['SNAKE_NEWTON_TASK_ROOT'])
code=Path(os.environ['PYTHONPATH']).parent
lock=(code/'environments/isaac_sim/requirements-newton-cu128.lock.txt').read_text().splitlines()
(root/'non-torch.lock.txt').write_text('\n'.join(line for line in lock if not line.startswith(('torch==','torchvision==')))+'\n')
PY
"$SNAKE_NEWTON_PYTHON" -B -m pip install --no-deps -r "$SNAKE_NEWTON_TASK_ROOT/non-torch.lock.txt"
"$SNAKE_NEWTON_PYTHON" -B -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0+cu128 torchvision==0.26.0+cu128
for newton_package in isaaclab isaaclab_newton isaaclab_contrib isaaclab_ov isaaclab_physx; do
  "$SNAKE_NEWTON_PYTHON" -B -m pip install --no-deps --no-build-isolation -e "$SNAKE_NEWTON_TASK_ROOT/IsaacLab/source/$newton_package"
done
"$SNAKE_NEWTON_PYTHON" -B -m pip freeze > "$SNAKE_NEWTON_TASK_ROOT/environment_freeze.txt"
printf '%s\n' "$newton_commit" > "$SNAKE_NEWTON_TASK_ROOT/isaaclab_commit.txt"
echo 'Installation finished. Run the real environment smoke entry to verify GPU physics and rendering.'

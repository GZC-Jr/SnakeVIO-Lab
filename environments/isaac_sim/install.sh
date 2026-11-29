#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
SNAKE_BOOTSTRAP="${SNAKE_BOOTSTRAP_PYTHON:-python3.10}"
"$SNAKE_BOOTSTRAP" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if [[ ! -x "$SNAKE_TASK_ROOT/venv/bin/python" ]]; then
  "$SNAKE_BOOTSTRAP" -m venv "$SNAKE_TASK_ROOT/venv"
fi
SNAKE_PYTHON="$SNAKE_TASK_ROOT/venv/bin/python"
"$SNAKE_PYTHON" -m pip install --index-url https://pypi.org/simple pip==25.0.1
SNAKE_REQUIREMENTS="$SNAKE_CODE/environments/isaac_sim/requirements.txt"
if [[ -f "$SNAKE_CODE/environments/isaac_sim/requirements.lock.txt" ]]; then
  SNAKE_REQUIREMENTS="$SNAKE_CODE/environments/isaac_sim/requirements.lock.txt"
fi
"$SNAKE_PYTHON" -m pip install --index-url https://pypi.org/simple --timeout 90 --retries 2 \
  --extra-index-url https://pypi.nvidia.com --report "$SNAKE_TASK_ROOT/install-report.json" -r "$SNAKE_REQUIREMENTS"
if [[ ! -d "$SNAKE_TASK_ROOT/offline-deps/pxr" ]]; then
  "$SNAKE_PYTHON" -m pip install --index-url https://pypi.org/simple --target "$SNAKE_TASK_ROOT/offline-deps" \
    -r "$SNAKE_CODE/environments/isaac_sim/offline-requirements.txt"
fi
"$SNAKE_PYTHON" -m pip check
"$SNAKE_PYTHON" -m pip freeze > "$SNAKE_TASK_ROOT/installed-freeze.txt"

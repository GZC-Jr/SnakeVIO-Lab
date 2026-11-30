#!/usr/bin/env bash
# Explicit environment selection; no uv project synchronization and no HOME override.
set -euo pipefail
SNAKE_NEWTON_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SNAKE_NEWTON_WORKSPACE="$(cd -- "$SNAKE_NEWTON_CODE/.." && pwd -P)"
: "${SNAKE_NEWTON_TASK_ROOT:?Set an independent workspace/scratch task directory}"
: "${SNAKE_NEWTON_PYTHON:?Select the validated Python interpreter explicitly}"
: "${SNAKE_NEWTON_GPU:?Select one currently suitable GPU UUID or physical index}"
export SNAKE_NEWTON_TASK_ROOT="$(realpath -m -- "$SNAKE_NEWTON_TASK_ROOT")"
case "$SNAKE_NEWTON_TASK_ROOT/" in
  "$SNAKE_NEWTON_WORKSPACE/scratch/"*) ;;
  *) echo 'Newton task root must resolve inside workspace/scratch' >&2; return 2 ;;
esac
mkdir -p "$SNAKE_NEWTON_TASK_ROOT"/{tmp,cache/warp,cache/cuda,config,share,logs}
export TMPDIR="$SNAKE_NEWTON_TASK_ROOT/tmp" TMP="$SNAKE_NEWTON_TASK_ROOT/tmp" TEMP="$SNAKE_NEWTON_TASK_ROOT/tmp"
export XDG_CACHE_HOME="$SNAKE_NEWTON_TASK_ROOT/cache" XDG_CONFIG_HOME="$SNAKE_NEWTON_TASK_ROOT/config" XDG_DATA_HOME="$SNAKE_NEWTON_TASK_ROOT/share"
export UV_CACHE_DIR="$SNAKE_NEWTON_TASK_ROOT/cache/uv" UV_PYTHON_INSTALL_DIR="$SNAKE_NEWTON_TASK_ROOT/python" UV_PYTHON_BIN_DIR="$SNAKE_NEWTON_TASK_ROOT/bin"
export UV_TOOL_DIR="$SNAKE_NEWTON_TASK_ROOT/tools" UV_TOOL_BIN_DIR="$SNAKE_NEWTON_TASK_ROOT/bin" PIP_CACHE_DIR="$SNAKE_NEWTON_TASK_ROOT/cache/pip"
export CUDA_CACHE_PATH="$SNAKE_NEWTON_TASK_ROOT/cache/cuda" WARP_CACHE_PATH="$SNAKE_NEWTON_TASK_ROOT/cache/warp" TORCH_HOME="$SNAKE_NEWTON_TASK_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$SNAKE_NEWTON_TASK_ROOT/cache/torch_extensions" MPLCONFIGDIR="$SNAKE_NEWTON_TASK_ROOT/config/matplotlib" NUMBA_CACHE_DIR="$SNAKE_NEWTON_TASK_ROOT/cache/numba"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH="$SNAKE_NEWTON_CODE/src" CUDA_VISIBLE_DEVICES="$SNAKE_NEWTON_GPU" MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GIT_LFS_SKIP_SMUDGE=1
ulimit -c 0

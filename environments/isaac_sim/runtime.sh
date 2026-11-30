#!/usr/bin/env bash
# Source from installation and execution entry points; never change HOME.
set -euo pipefail
SNAKE_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SNAKE_WORKSPACE="$(cd -- "$SNAKE_CODE/.." && pwd -P)"
export SNAKE_TASK_ROOT="${SNAKE_TASK_ROOT:-$SNAKE_WORKSPACE/scratch/isaac_sim_run_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
export SNAKE_ISAACSIM_ENV_ROOT="${SNAKE_ISAACSIM_ENV_ROOT:-$SNAKE_WORKSPACE/data/environments/snakevio-isaacsim45-v1}"
export SNAKE_ISAACSIM_PYTHON="${SNAKE_ISAACSIM_PYTHON:-$SNAKE_ISAACSIM_ENV_ROOT/venv/bin/python}"
case "$(realpath -m -- "$SNAKE_TASK_ROOT")/" in
  "$SNAKE_WORKSPACE/scratch/"*) ;;
  *) echo 'SNAKE_TASK_ROOT must resolve inside workspace/scratch' >&2; return 2 ;;
esac
export TMPDIR="$SNAKE_TASK_ROOT/tmp" TMP="$SNAKE_TASK_ROOT/tmp" TEMP="$SNAKE_TASK_ROOT/tmp"
export XDG_CACHE_HOME="$SNAKE_TASK_ROOT/cache/xdg"
export XDG_CONFIG_HOME="$SNAKE_TASK_ROOT/config"
export XDG_DATA_HOME="$SNAKE_TASK_ROOT/local_share"
export XDG_STATE_HOME="$SNAKE_TASK_ROOT/state"
export XDG_RUNTIME_DIR="$SNAKE_TASK_ROOT/runtime"
export PIP_CACHE_DIR="$SNAKE_TASK_ROOT/cache/pip"
export CUDA_CACHE_PATH="$SNAKE_TASK_ROOT/cache/cuda"
export __GL_SHADER_DISK_CACHE_PATH="$SNAKE_TASK_ROOT/cache/gl"
export MPLCONFIGDIR="$SNAKE_TASK_ROOT/config/matplotlib"
export TORCH_HOME="$SNAKE_TASK_ROOT/cache/torch"
export NUMBA_CACHE_DIR="$SNAKE_TASK_ROOT/cache/numba"
export OPTIX_CACHE_PATH="$SNAKE_TASK_ROOT/cache/optix"
export OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1
export OMNI_CONFIG_PATH="$SNAKE_TASK_ROOT/config/omniverse"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH="$SNAKE_CODE/src${PYTHONPATH:+:$PYTHONPATH}"
for SNAKE_CACHE_DIR in "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$XDG_RUNTIME_DIR" "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH" "$__GL_SHADER_DISK_CACHE_PATH" "$MPLCONFIGDIR" "$TORCH_HOME" "$NUMBA_CACHE_DIR" "$OPTIX_CACHE_PATH" "$OMNI_CONFIG_PATH"; do
  mkdir -p -- "$SNAKE_CACHE_DIR"
done
chmod 700 "$XDG_RUNTIME_DIR"
if [[ ! -f "$OMNI_CONFIG_PATH/omniverse.toml" ]]; then
  cat > "$OMNI_CONFIG_PATH/omniverse.toml" <<EOF
[paths]
data_root = "$SNAKE_TASK_ROOT/local_share/ov/data"
cache_root = "$SNAKE_TASK_ROOT/cache/ov"
logs_root = "$SNAKE_TASK_ROOT/logs/ov"
EOF
fi

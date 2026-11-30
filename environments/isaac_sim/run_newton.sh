#!/usr/bin/env bash
# Usage: run_newton.sh <existing writable rollout or task root> <Python arguments...>
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/newton_runtime.sh"
if [[ $# -lt 2 ]]; then
  echo 'Usage: run_newton.sh WRITE_ROOT PYTHON_ARGUMENTS...' >&2; exit 2
fi
newton_write_root="$(realpath -e -- "$1")"
shift
case "$newton_write_root/" in
  "$SNAKE_NEWTON_TASK_ROOT/"*|"$SNAKE_NEWTON_WORKSPACE/outputs/rollouts/"*) ;;
  *) echo 'Write root must be an existing task directory or raw rollout' >&2; exit 2 ;;
esac
exec bwrap --die-with-parent --ro-bind / / \
  --bind "$SNAKE_NEWTON_TASK_ROOT" "$SNAKE_NEWTON_TASK_ROOT" \
  --bind "$newton_write_root" "$newton_write_root" \
  --dev-bind /dev /dev --proc /proc --chdir "$SNAKE_NEWTON_CODE" \
  nice -n 19 "$SNAKE_NEWTON_PYTHON" -B "$@"

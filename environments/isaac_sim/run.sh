#!/usr/bin/env bash
# Fail closed on writes outside the workspace; requires unprivileged bubblewrap.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
SNAKE_EFFECTIVE_CWD="$(realpath -m -- "${SNAKE_RUN_CWD:-$SNAKE_CODE}")"
case "$SNAKE_EFFECTIVE_CWD/" in
  "$SNAKE_WORKSPACE/"*) ;;
  *) echo 'Runtime working directory must be inside workspace' >&2; exit 2 ;;
esac
command -v bwrap >/dev/null || { echo 'Install bubblewrap or audit an equivalent filesystem sandbox first.' >&2; exit 2; }
exec bwrap --die-with-parent --ro-bind / / \
  --bind "$SNAKE_WORKSPACE" "$SNAKE_WORKSPACE" --dev-bind /dev /dev --proc /proc \
  --chdir "$SNAKE_EFFECTIVE_CWD" "$SNAKE_TASK_ROOT/venv/bin/python" "$@"

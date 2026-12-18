#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: bash run_cloud.sh PROJECT_ROOT NEW_OUTPUT [DEVICE] [OPTIONS...]\n' >&2
    exit 2
fi
ROOT="$1"
OUT="$2"
shift 2
DEVICE=cuda:0
if [[ $# -gt 0 && "$1" != --* ]]; then
    DEVICE="$1"
    shift
fi
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1

exec "$PYTHON" -u "$HERE/run_adaptive5_cascade.py" \
    --root "$ROOT" --out "$OUT" --device "$DEVICE" "$@"

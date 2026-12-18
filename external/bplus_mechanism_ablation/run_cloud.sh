#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: bash run_cloud.sh PROJECT_ROOT OUTPUT [DEVICE] [OPTIONS...]\n' >&2
    exit 2
fi

root="$1"
out="$2"
shift 2
device=cuda:0
if [[ $# -gt 0 && "$1" != --* ]]; then
    device="$1"
    shift
fi
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

exec "${PYTHON_BIN:-python}" -u "$here/run_ablation.py" \
    --root "$root" --out "$out" --device "$device" "$@"

#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:?Usage: bash run_cloud.sh PROJECT_ROOT FRESH_OUT [DEVICE] [FOUR_ROUND_OUT]}"
OUT="${2:?Supply a fresh output directory}"
DEVICE="${3:-cuda:0}"
PRIOR="${4:-}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON_BIN:-python}"
GATE4="$HERE/rollback_gate_val.json"
GATE5="$HERE/rollback_gate_val5.json"

if [[ -n "$PRIOR" ]]; then
    PRIOR="$(cd -- "$PRIOR" && pwd)"
    for run in fixed1 fixed2 fixed3 fixed4 adaptive_rollback; do
        if [[ ! -s "$PRIOR/$run/protocol.json" || ! -s "$PRIOR/$run/routing.csv" ]]; then
            printf 'Missing prior evaluation or routing: %s\n' "$PRIOR/$run" >&2
            exit 1
        fi
    done
fi

"$PYTHON" "$HERE/evaluate_iterations.py" --root "$ROOT" --gate-model "$GATE5" --preflight
mkdir -p -- "$(dirname -- "$OUT")"
mkdir -- "$OUT"

if [[ -n "$PRIOR" ]]; then
    for rounds in 1 2 3 4; do
        ln -s -- "$PRIOR/fixed$rounds" "$OUT/fixed$rounds"
    done
    ln -s -- "$PRIOR/adaptive_rollback" "$OUT/adaptive_rollback4"
else
    for rounds in 1 2 3 4; do
        "$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
            --iterations "$rounds" --out "$OUT/fixed$rounds" 2>&1 | tee "$OUT/fixed$rounds.log"
    done
    "$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
        --gate-model "$GATE4" --out "$OUT/adaptive_rollback4" 2>&1 | tee "$OUT/adaptive_rollback4.log"
fi

"$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
    --iterations 5 --out "$OUT/fixed5" 2>&1 | tee "$OUT/fixed5.log"
"$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
    --gate-model "$GATE5" --out "$OUT/adaptive_rollback5" 2>&1 | tee "$OUT/adaptive_rollback5.log"
"$PYTHON" -u "$HERE/summarize.py" "$OUT" 2>&1 | tee "$OUT/comparison.log"

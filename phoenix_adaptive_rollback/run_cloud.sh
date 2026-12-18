#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:?Usage: bash run_cloud.sh /root/rgb-d /fresh/output/path [cuda:0]}"
OUT="${2:?Supply a fresh output directory}"
DEVICE="${3:-cuda:0}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GATE="${PHOENIX_GATE_MODEL:-$HERE/rollback_gate_val.json}"
PYTHON="${PYTHON_BIN:-python}"

"$PYTHON" "$HERE/evaluate_iterations.py" --root "$ROOT" --gate-model "$GATE" --preflight
mkdir -p -- "$(dirname -- "$OUT")"
mkdir -- "$OUT"
for rounds in 1 2 3 4; do
    "$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
        --iterations "$rounds" --out "$OUT/fixed$rounds" 2>&1 | tee "$OUT/fixed$rounds.log"
done
"$PYTHON" -u "$HERE/evaluate_iterations.py" --root "$ROOT" --device "$DEVICE" \
    --gate-model "$GATE" --out "$OUT/adaptive_rollback" 2>&1 | tee "$OUT/adaptive_rollback.log"
"$PYTHON" -u "$HERE/summarize.py" "$OUT" 2>&1 | tee "$OUT/comparison.log"

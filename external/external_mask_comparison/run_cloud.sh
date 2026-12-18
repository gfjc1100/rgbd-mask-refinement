#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash run_cloud.sh PROJECT_ROOT OUTPUT [DEVICE] [--mode adapt|official] [--method all|cascadepsp|segrefiner_lr|samrefiner] [--epochs N] [--seed N] [--phase all|train|test|merge|verify|smoke] [--setup]'
}
if (( $# < 2 )); then usage >&2; exit 2; fi
ROOT="$(cd -- "$1" && pwd)"
OUT="$2"
shift 2
DEVICE=cuda:0
if [[ $# -gt 0 && "$1" != --* ]]; then DEVICE="$1"; shift; fi
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ASSETS="${EXTERNAL_REFINER_ASSETS:-$HERE/assets}"
MODE=adapt
PHASE=all
METHOD=all
EPOCHS=1
SEED=0
SETUP=0
while (( $# )); do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;
        --method) METHOD="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --setup) SETUP=1; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$MODE" in adapt|official) ;; *) usage >&2; exit 2;; esac
case "$PHASE" in all|train|test|merge|verify|smoke) ;; *) usage >&2; exit 2;; esac
case "$METHOD" in
    all) METHODS=(cascadepsp segrefiner_lr samrefiner) ;;
    cascadepsp|segrefiner_lr|samrefiner) METHODS=("$METHOD") ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$MODE" == official && "$PHASE" == train ]]; then
    echo 'Official mode uses the authors’ fixed weights. Select adapt for training.' >&2
    exit 2
fi
if (( SETUP )); then
    bash "$HERE/setup_cloud.sh" "$METHOD"
fi
MAIN="${MAIN_PYTHON_BIN:-$ASSETS/main/bin/python}"
SEG="${SEG_PYTHON_BIN:-$ASSETS/seg/bin/python}"
if [[ ! -x "$MAIN" ]]; then
    if [[ -n "${MAIN_PYTHON_BIN:-}" ]]; then command -v "$MAIN" >/dev/null; else MAIN="${PYTHON_BIN:-python}"; fi
fi
export PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$OUT"
OUT="$(cd -- "$OUT" && pwd)"
COMMON=(--root "$ROOT" --assets "$ASSETS" --device "$DEVICE" --mode "$MODE" --seed "$SEED")

if [[ "$PHASE" == verify ]]; then
    exec "$MAIN" -u "$HERE/run_external.py" verify "${COMMON[@]}"
fi
if [[ "$PHASE" == merge ]]; then
    exec "$MAIN" -u "$HERE/run_external.py" merge "${COMMON[@]}" --out "$OUT"
fi

run_stage() {
    local python="$1" method="$2" stage="$3" target="$OUT/$2/$3"
    shift 3
    if [[ -f "$target/COMPLETE" ]]; then
        echo "Reusing completed $method/$stage: $target"
        "$MAIN" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert (p["mode"],p["method"],p["seed"])==(sys.argv[2],sys.argv[3],int(sys.argv[4])); assert "epochs" not in p or p["epochs"]==int(sys.argv[5])' \
            "$target/protocol.json" "$MODE" "$method" "$SEED" "$EPOCHS"
        return
    fi
    mkdir -p -- "$OUT/$method"
    local attempt
    attempt="$(mktemp -d "$OUT/$method/$stage.attempt.XXXXXX")"
    if "$python" -u "$HERE/run_external.py" "$stage" "${COMMON[@]}" --method "$method" \
        --epochs "$EPOCHS" --out "$attempt/result" "$@" 2>&1 | tee "$attempt/run.log"; then
        mv -- "$attempt/run.log" "$attempt/result/run.log"
        mv -T -- "$attempt/result" "$target"
        rmdir -- "$attempt"
    else
        echo "$method/$stage stopped. Logs: $attempt/run.log" >&2
        return 1
    fi
}

for name in "${METHODS[@]}"; do
    PY="$MAIN"
    if [[ "$name" == segrefiner_lr ]]; then PY="$SEG"; fi
    if ! command -v "$PY" >/dev/null; then
        echo "Python environment missing for $name. Run setup_cloud.sh $name." >&2
        exit 1
    fi
    if [[ "$PHASE" == smoke ]]; then
        "$PY" -u "$HERE/run_external.py" smoke "${COMMON[@]}" --method "$name"
        continue
    fi
    if [[ "$MODE" == adapt && ( "$PHASE" == all || "$PHASE" == train ) ]]; then
        run_stage "$PY" "$name" train
    fi
    if [[ "$PHASE" == all || "$PHASE" == test ]]; then
        OPTS=()
        if [[ "$MODE" == adapt ]]; then OPTS=(--selected "$OUT/$name/train"); fi
        run_stage "$PY" "$name" test "${OPTS[@]}"
    fi
done

if [[ "$METHOD" == all && ( "$PHASE" == all || "$PHASE" == test ) ]]; then
    "$MAIN" -u "$HERE/run_external.py" merge "${COMMON[@]}" --out "$OUT"
fi

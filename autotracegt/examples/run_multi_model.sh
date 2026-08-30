#!/usr/bin/env bash
# Example: run the pipeline for one dataset across several coder models,
# one OS process per model (models run in parallel; seeds run sequentially
# inside each process via --n-runs).
#
# Usage:  bash examples/run_multi_model.sh [dataset]
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="${1:-tau_bench}"
MODELS=(gpt-4.1-mini gpt-5-mini gpt-5)
LOG_DIR="examples/_logs"
mkdir -p "$LOG_DIR"

# Load OPENAI_API_KEY from .env if it is not already exported.
if [[ -z "${OPENAI_API_KEY:-}" && -f .env ]]; then
    OPENAI_API_KEY="$(sed -n 's/^OPENAI_API_KEY[[:space:]]*=[[:space:]]*\(.*\)$/\1/p' .env | head -1)"
    export OPENAI_API_KEY
fi
: "${OPENAI_API_KEY:?OPENAI_API_KEY must be set in env or .env}"

COMMON_ARGS=(
    --dataset "$DATASET"
    --endpoint openai
    --sample-sizes 540      # one run per size; 540 = 18 batches of 30
    --batch-size 30
    --chunk-size 50
    --concurrency 8
    --n-runs 3              # seeds 42, 43, 44
    --seed 42
)

PIDS=()
cleanup() {
    local rc=$?
    (( ${#PIDS[@]} > 0 )) && kill "${PIDS[@]}" 2>/dev/null || true
    exit "$rc"
}
trap cleanup INT TERM

for MODEL in "${MODELS[@]}"; do
    TAG="$(echo "$MODEL" | tr '.-' '_')"
    LOG="$LOG_DIR/${DATASET}_${TAG}.log"
    echo "  -> $MODEL  (log: $LOG)"
    python -u pipeline.py "${COMMON_ARGS[@]}" --model "$MODEL" > "$LOG" 2>&1 &
    PIDS+=($!)
done

echo "Launched ${#MODELS[@]} processes. Tail with:  tail -F $LOG_DIR/${DATASET}_*.log"

FAIL=0
for i in "${!MODELS[@]}"; do
    wait "${PIDS[$i]}" && echo "  ok  ${MODELS[$i]}" || { echo "  FAILED  ${MODELS[$i]}"; FAIL=$((FAIL+1)); }
done
trap - INT TERM

(( FAIL > 0 )) && { echo "$FAIL model process(es) failed — see $LOG_DIR/."; exit 1; }
echo "Done. Runs are under coding_results/${DATASET}_*."

#!/usr/bin/env bash
set -euo pipefail
MODE="${1:?Usage: run_eval.sh ruler|longbench_pro|latency --output-dir PATH ...}"
shift
case "$MODE" in ruler|longbench_pro|latency) ;; *) echo "Unknown evaluation: $MODE" >&2; exit 2;; esac
ARGS=("$@")
for ARG in "${ARGS[@]}"; do
  if [[ "$ARG" == --help || "$ARG" == -h ]]; then exec python -m "benchmarks.$MODE" "${ARGS[@]}"; fi
done
OUTPUT=""
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[i]}" == --output-dir ]]; then OUTPUT="${ARGS[i+1]:-}"; fi
  if [[ "${ARGS[i]}" == --output-dir=* ]]; then OUTPUT="${ARGS[i]#--output-dir=}"; fi
done
if [[ -z "$OUTPUT" ]]; then echo "--output-dir is required" >&2; exit 2; fi
mkdir -p "$OUTPUT/logs"
LOG="$OUTPUT/logs/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export MAX_JOBS="${MAX_JOBS:-2}"
echo "hostname=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} log=$LOG"
python -m "benchmarks.$MODE" "${ARGS[@]}" 2>&1 | tee "$LOG"

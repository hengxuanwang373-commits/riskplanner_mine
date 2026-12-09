#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
export GIT_OPTIONAL_LOCKS=0
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2,3,5}"
python_bin="${READ_PYTHON:-/root/miniconda3/envs/riskplanner/bin/python}"
reports="$repo/logs/1209/read_plug_and_play_v1/codex_reports"
runner=("$python_bin" -B -m navsim.planning.script.run_read_stage2)
mkdir -p "$reports"

case "${1:-all}" in
    all)
        "${runner[@]}" verify-before > "$reports/stage2_verify_before.log" 2>&1
        "${runner[@]}" metric-cache > "$reports/stage2_metric_cache.log" 2>&1 &
        cache_pid=$!
        "${runner[@]}" predictions > "$reports/stage2_predictions.log" 2>&1
        wait "$cache_pid"
        "${runner[@]}" baseline > "$reports/stage2_baseline.log" 2>&1 &
        score_pid=$!
        "${runner[@]}" train-shared > "$reports/stage2_training.log" 2>&1
        wait "$score_pid"
        "${runner[@]}" health > "$reports/stage2_health.log" 2>&1
        "${runner[@]}" verify-after > "$reports/stage2_verify_after.log" 2>&1
        "${runner[@]}" report
        ;;
    *)
        "${runner[@]}" "$@"
        ;;
esac

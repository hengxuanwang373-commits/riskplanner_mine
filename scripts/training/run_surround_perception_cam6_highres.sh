#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$(dirname "$repo_root")/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

python_bin="${PYTHON_BIN:-python}"
config=surround_perception_cam6_highres
mode="${1:-}"
case "$mode" in
    --check-config)
        shift
        exec "$python_bin" -m navsim.planning.script.run_surround_perception --config-name "$config" --cfg job "$@"
        ;;
    --benchmark-only) shift ;;
esac

# Each microbatch is measured in a fresh process on the first visible GPU.
report_dir="${CAM6_BENCHMARK_DIR:-$(mktemp -d "$repo_root/test/cam6_highres_benchmark.XXXXXX")}"
bench() {
    local batch="$1" accum="$2" report="$3"
    shift 3
    "$python_bin" tools/benchmark_surround_cam6_highres.py \
        --batch-size "$batch" --accumulation "$accum" --report "$report" "$@"
}
is_under_limit() {
    "$python_bin" -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["status"]=="ok" and r["peak_reserved_gib"] < 19))' "$1"
}
bench 16 1 "$report_dir/batch16.json" "$@"
bench 8 2 "$report_dir/batch8.json" "$@"
backbone_args=()
if is_under_limit "$report_dir/batch16.json"; then
    batch=16
    accum=1
else
    batch=8
    accum=2
    if ! is_under_limit "$report_dir/batch8.json"; then
        backbone_args=(model.backbone_grad_checkpointing=true)
        bench 8 2 "$report_dir/batch8_checkpointing.json" "$@" "${backbone_args[@]}"
        if ! is_under_limit "$report_dir/batch8_checkpointing.json"; then
            echo "Batch 8 with backbone recomputation did not meet the 19 GiB budget. See $report_dir." >&2
            exit 1
        fi
    fi
fi
echo "Using batch $batch × 4 GPUs × accumulation $accum. Reports: $report_dir"
if [[ "$mode" == --benchmark-only ]]; then
    exit 0
fi
exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node=4 --module \
    navsim.planning.script.run_surround_perception --config-name "$config" "$@" \
    "batch_size=$batch" "trainer.accumulate_grad_batches=$accum" "${backbone_args[@]}"

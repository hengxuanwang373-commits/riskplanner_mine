#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$(dirname "$repo_root")/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

python_bin="${PYTHON_BIN:-python}"
batch_size="${PER_GPU_BATCH_SIZE:-16}"
case "$batch_size" in
    8) accumulation=2 ;;
    16) accumulation=1 ;;
    *) echo "PER_GPU_BATCH_SIZE must be 8 or 16 to keep an effective batch of 64" >&2; exit 2 ;;
esac

args=(
    "batch_size=$batch_size" "trainer.accumulate_grad_batches=$accumulation"
    "+save_every_epoch=true"
)
if [[ "${1:-}" == --check-config ]]; then
    shift
    exec "$python_bin" -m navsim.planning.script.run_surround_perception --cfg job "${args[@]}" "$@"
fi

# Populate the official weight cache before the four workers start.
"$python_bin" -c 'from torchvision.models import ResNet34_Weights; ResNet34_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node=4 --module \
    navsim.planning.script.run_surround_perception "${args[@]}" "$@"

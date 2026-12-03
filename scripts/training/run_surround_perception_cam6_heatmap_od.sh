#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
runtime="$repo_root/logs/heatmap_od/runtime"
mkdir -p "$runtime"/{tmp,cache,config,state,data,matplotlib}

# Keep the Unix socket path short for PyTorch DataLoader workers.
export TMPDIR="/proc/$$/cwd/logs/heatmap_od/runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_STATE_HOME="$runtime/state" XDG_DATA_HOME="$runtime/data"
export TORCH_HOME="$runtime/cache/torch" CUDA_CACHE_PATH="$runtime/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torchinductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export HF_HOME="$runtime/cache/huggingface" NUMBA_CACHE_DIR="$runtime/cache/numba"
export MPLCONFIGDIR="$runtime/matplotlib" PYTHONDONTWRITEBYTECODE=1 GDAL_PAM_ENABLED=NO
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$(dirname "$repo_root")/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1

python_bin="${PYTHON_BIN:-python}"
entry=navsim.planning.script.run_surround_perception
config=surround_perception_cam6_heatmap_od
case "${1:-}" in
    --check-config)
        shift
        exec "$python_bin" -m "$entry" --config-name "$config" --cfg job --resolve "$@"
        ;;
    --calibrate)
        shift
        exec "$python_bin" -m tools.calibrate_surround_perception "$@"
        ;;
esac
output=""
for argument in "$@"; do
    case "$argument" in
        output_dir=*) output="${argument#output_dir=}" ;;
        hydra.run.dir=*|hydra.sweep.dir=*)
            echo "Set output_dir to control where this launcher writes." >&2
            exit 2
            ;;
    esac
done
output_args=()
if [[ -z "$output" ]]; then
    output="$(mktemp -d "$repo_root/logs/heatmap_od/$(date +%Y%m%d_%H%M%S).XXXXXX")"
    output_args=("output_dir=$output")
fi
case "$(realpath -m -- "$output")" in
    "$repo_root"/*) ;;
    *) echo "output_dir must be inside $repo_root" >&2; exit 2 ;;
esac
mkdir -p "$output"
echo "Four-GPU heatmap OD output: $output"
exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node=4 --module \
    "$entry" --config-name "$config" "$@" "${output_args[@]}"

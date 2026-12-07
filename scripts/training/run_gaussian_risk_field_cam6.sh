#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$repo_root"
log_root="$repo_root/logs/1205"
runtime="$log_root/runtime"
runtime_dirs=("$runtime"/{tmp,cache,config,state,data,matplotlib,pycache,hydra,torchrun})
runtime_dirs+=("$runtime/cache"/{torch,cuda,torchinductor,triton,huggingface,numba,wandb})
for directory in "${runtime_dirs[@]}"; do
    if [[ "$(realpath -m -- "$directory")" != "$directory" ]]; then
        echo "Runtime path must resolve to $directory" >&2
        exit 2
    fi
done
mkdir -p "$repo_root/logs/$(date +%m%d)" "${runtime_dirs[@]}"
export TMPDIR="$runtime/tmp" TEMP="$runtime/tmp" TMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_STATE_HOME="$runtime/state" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$runtime/matplotlib" TORCH_HOME="$runtime/cache/torch"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX="$runtime/pycache"
export CUDA_CACHE_PATH="$runtime/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torchinductor"
export TRITON_CACHE_DIR="$runtime/cache/triton" HF_HOME="$runtime/cache/huggingface" NUMBA_CACHE_DIR="$runtime/cache/numba"
export GDAL_PAM_ENABLED=NO WANDB_DIR="$runtime" WANDB_CACHE_DIR="$runtime/cache/wandb"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$(dirname "$repo_root")/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python_bin=/root/miniconda3/envs/riskplanner/bin/python
entry=navsim.planning.script.run_gaussian_risk_field
config=gaussian_risk_field_cam6
check=false
if [[ "${1:-}" == --check-config ]]; then
    check=true
    shift
fi
processes="${GRF_NPROC:-4}"
output="$log_root/gaussian_risk_field_$(date +%Y%m%d_%H%M%S)"
arguments=()
for argument in "$@"; do
    case "$argument" in
        output_dir=*) output="${argument#output_dir=}" ;;
        hydra.*|+hydra.*|++hydra.*|~hydra.*|--*|-m|-cd|-cn|-cp)
            echo "Use output_dir and Hydra job overrides to configure this launcher." >&2
            exit 2
            ;;
        *) arguments+=("$argument") ;;
    esac
done
output="$(realpath -m -- "$output")"
case "$output" in
    "$log_root"/*) ;;
    *) echo "output_dir must be inside $log_root" >&2; exit 2 ;;
esac
if ! [[ "$processes" =~ ^[1-9][0-9]*$ ]]; then
    echo "GRF_NPROC must be a positive integer." >&2
    exit 2
fi
options=(--config-name "$config" "output_dir=$output" "trainer.devices=$processes")
if "$check"; then
    exec "$python_bin" -B -m "$entry" "${options[@]}" "${arguments[@]}" --cfg job --resolve
fi
if [[ "$processes" == 1 ]]; then
    exec "$python_bin" -B -m "$entry" "${options[@]}" "${arguments[@]}"
fi
exec "$python_bin" -B -m torch.distributed.run --standalone --nproc_per_node="$processes" \
    --log-dir "$runtime/torchrun" --no-python "$python_bin" -B -m "$entry" "${options[@]}" "${arguments[@]}"

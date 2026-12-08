#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
log_date="${LOG_DATE:-$(date +%m%d)}"
export RISKPLANNER_LOG_DATE="$log_date"
runtime="$repo_root/logs/$log_date/rt/perception"
export TMPDIR="$repo_root/logs/$log_date/tmp"
if (( ${#TMPDIR} >= 60 )); then
    echo "TMPDIR must be shorter than 60 characters for Unix sockets." >&2
    exit 2
fi
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_STATE_HOME="$runtime/state" XDG_DATA_HOME="$runtime/data"
export XDG_RUNTIME_DIR="$runtime/xdg-runtime"
export TORCH_HOME="$runtime/cache/torch" CUDA_CACHE_PATH="$runtime/cache/cuda"
export TORCH_EXTENSIONS_DIR="$runtime/cache/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torchinductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export HF_HOME="$runtime/cache/huggingface" NUMBA_CACHE_DIR="$runtime/cache/numba"
export MPLCONFIGDIR="$runtime/matplotlib" PYTHONPYCACHEPREFIX="$runtime/pycache"
export PYTHONDONTWRITEBYTECODE=1 GDAL_PAM_ENABLED=NO
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$(dirname "$repo_root")/dataset}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
mkdir -p "$TMPDIR" "$runtime"/{cache,config,state,data,matplotlib,pycache,torchrun}
mkdir -p -m 700 "$XDG_RUNTIME_DIR"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
IFS=, read -ra gpu_ids <<< "$GPUS"
num_gpus="${#gpu_ids[@]}"
export CUDA_VISIBLE_DEVICES="$GPUS"
output_dir="${OUTPUT_DIR:-$repo_root/logs/$log_date/perception_full_trainval_8e}"
python_bin=/root/miniconda3/envs/riskplanner/bin/python

exec "$python_bin" -B -m torch.distributed.run --standalone --nproc_per_node="$num_gpus" \
    --log-dir "$runtime/torchrun" --no-python "$python_bin" -B -m navsim.planning.script.run_surround_perception \
    --config-name surround_perception_cam6_full_trainval "output_dir=$output_dir" "trainer.devices=$num_gpus" "$@"

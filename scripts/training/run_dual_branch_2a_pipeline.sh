#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$repo_root"
day="$repo_root/logs/1208"
runtime="$day/rt/option2a"
short_tmp="$day/tmp"
for path in "$runtime" "$short_tmp"; do
    if [[ "$(realpath -m -- "$path")" != "$path" ]]; then
        echo "Unexpected runtime symlink at $path" >&2
        exit 2
    fi
done
if (( ${#short_tmp} >= 60 )); then
    echo "TMPDIR must be shorter than 60 characters" >&2
    exit 2
fi
GPUS="${GPUS:-2,3,4,5}"
VARIANTS="${VARIANTS:-M3_2A M2_2A M1_2A}"
EPOCHS="${EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-32}"
OUTPUT_DIR="$(realpath -m -- "${OUTPUT_DIR:-$day/ablation_dual_branch_2a}")"
CACHE_3CAM_DIR="$(realpath -m -- "${CACHE_3CAM_DIR:-$day/dual_branch_3cam_cache}")"
CACHE_6CAM_DIR="${CACHE_6CAM_DIR:-$repo_root/logs/1207/frozen_full_perception_cache}"
python_bin="${PYTHON_BIN:-/root/miniconda3/envs/riskplanner/bin/python}"
for path in "$OUTPUT_DIR" "$CACHE_3CAM_DIR"; do
    if [[ "$path" != "$day/"* ]]; then
        echo "Outputs must be under $day" >&2
        exit 2
    fi
done
if [[ ! "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPUS must be comma-separated device IDs" >&2
    exit 2
fi
IFS=, read -r -a ids <<< "$GPUS"
read -r -a variants <<< "$VARIANTS"
if (( ${#variants[@]} == 0 )); then
    echo "Provide at least one trainable variant" >&2
    exit 2
fi
for variant in "${variants[@]}"; do
    case "$variant" in
        M1_2A|M2_2A|M3_2A) ;;
        *) echo "Unknown trainable variant $variant" >&2; exit 2 ;;
    esac
done

mkdir -p "$short_tmp" "$runtime"/{cache,config,data,state,matplotlib,torchrun}
mkdir -p -m 700 "$runtime/xdg-runtime"
export TMPDIR="$short_tmp" TMP="$short_tmp" TEMP="$short_tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_STATE_HOME="$runtime/state" XDG_DATA_HOME="$runtime/data"
export XDG_RUNTIME_DIR="$runtime/xdg-runtime" RISKPLANNER_LOG_DATE=1208
export MPLCONFIGDIR="$runtime/matplotlib" TORCH_HOME="$runtime/cache/torch" CUDA_CACHE_PATH="$runtime/cache/cuda"
export HF_HOME="$runtime/cache/huggingface" NUMBA_CACHE_DIR="$runtime/cache/numba"
export TORCH_EXTENSIONS_DIR="$runtime/cache/extensions"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export PYTHONPYCACHEPREFIX="$runtime/pycache" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GDAL_PAM_ENABLED=NO
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

cache_flags=(--cache-3cam-dir "$CACHE_3CAM_DIR" --cache-6cam-dir "$CACHE_6CAM_DIR")
"$python_bin" -B -m navsim.agents.riskplanner.dual_branch_cache "${cache_flags[@]}" --gpus "$GPUS"

checkpoints=()
for variant in "${variants[@]}"; do
    CUDA_VISIBLE_DEVICES="$GPUS" "$python_bin" -B -m torch.distributed.run \
        --standalone --nproc-per-node="${#ids[@]}" --log-dir "$runtime/torchrun" --no-python \
        "$python_bin" -B -m navsim.planning.script.run_dual_branch_ablation train \
        --variant "$variant" --output-dir "$OUTPUT_DIR/$variant" "${cache_flags[@]}" \
        --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num-workers "${NUM_WORKERS:-2}"
    checkpoints+=("$variant=$OUTPUT_DIR/$variant/checkpoints/best.ckpt")
done

"$python_bin" -B -m navsim.planning.script.run_dual_branch_ablation evaluate "${cache_flags[@]}" \
    --output-dir "$OUTPUT_DIR/pdms_best" --checkpoints "${checkpoints[@]}" --gpus "$GPUS" --cpu-workers 28

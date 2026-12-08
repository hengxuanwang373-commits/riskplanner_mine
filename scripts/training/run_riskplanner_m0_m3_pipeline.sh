#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$repo_root"
log_date="${LOG_DATE:-$(date +%m%d)}"
export RISKPLANNER_LOG_DATE="$log_date"
log_root="$repo_root/logs/$log_date"
runtime="$log_root/rt"
short_tmp="$log_root/tmp"
if (( ${#short_tmp} >= 60 )) || [[ "$(realpath -m -- "$short_tmp")" != "$short_tmp" ]]; then
    echo "TMPDIR must resolve to $short_tmp and be shorter than 60 characters." >&2
    exit 2
fi
mkdir -p "$short_tmp"
export TMPDIR="$short_tmp" TEMP="$short_tmp" TMP="$short_tmp"
cache_dir="${CACHE_DIR:-$log_root/frozen_epoch05_trainval_cache}"
output_dir="${OUTPUT_DIR:-$log_root/ablation_full_m3_m0}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
DATASET_MODE="${DATASET_MODE:-full_trainval}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
VARIANTS="${VARIANTS:-M3 M2 M1 M0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-16}"
CACHE_WORKERS="${CACHE_WORKERS:-5}"
PDMS_SPLITS="${PDMS_SPLITS:-navtest_12146}"
EVAL_CHECKPOINT="${EVAL_CHECKPOINT:-best}"
PERCEPTION_CHECKPOINT="${PERCEPTION_CHECKPOINT:-}"
CALIBRATION_JSON="${CALIBRATION_JSON:-}"

case "$DATASET_MODE" in
    full_trainval|mini_trainval) ;;
    *) echo "DATASET_MODE must be full_trainval or mini_trainval." >&2; exit 2 ;;
esac
if ! [[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPUS must contain one or more comma-separated nonnegative device IDs." >&2
    exit 2
fi
IFS=, read -r -a gpu_ids <<< "$GPUS"
num_gpus="${#gpu_ids[@]}"
declare -A selected_gpus=()
for gpu in "${gpu_ids[@]}"; do
    id="${gpu#"${gpu%%[!0]*}"}"
    id="${id:-0}"
    if [[ ${selected_gpus[$id]+selected} ]]; then
        echo "GPUS must contain distinct device IDs." >&2
        exit 2
    fi
    selected_gpus[$id]=1
done
read -r -a variants <<< "$VARIANTS"
if [[ "${#variants[@]}" == 0 ]]; then
    echo "Specify at least one variant." >&2
    exit 2
fi
for variant in "${variants[@]}"; do
    case "$variant" in
        M0|M1|M2|M3) ;;
        *) echo "Unknown variant $variant." >&2; exit 2 ;;
    esac
done
case "$EVAL_CHECKPOINT" in
    best|last|both) ;;
    *) echo "EVAL_CHECKPOINT must be best, last, or both." >&2; exit 2 ;;
esac
read -r -a pdms_splits <<< "$PDMS_SPLITS"
if [[ "${#pdms_splits[@]}" == 0 ]]; then
    echo "Specify at least one PDMS split." >&2
    exit 2
fi
cache_modes=("$DATASET_MODE" navtest_pdms)
for split in "${pdms_splits[@]}"; do
    case "$split" in
        navtest_12146) ;;
        mini_val_794) cache_modes+=(mini_val_pdms) ;;
        *) echo "Unknown PDMS split $split." >&2; exit 2 ;;
    esac
done
perception_flags=()
if [[ -n "$PERCEPTION_CHECKPOINT" ]]; then
    perception_flags+=(--perception-checkpoint "$PERCEPTION_CHECKPOINT")
fi
train_flags=("${perception_flags[@]}")
if [[ -n "$CALIBRATION_JSON" ]]; then
    train_flags+=(--calibration-json "$CALIBRATION_JSON")
fi
if [[ "$DATASET_MODE" == full_trainval ]]; then
    train_flags+=(--require-full-trainval)
fi

cache_dir="$(realpath -m -- "$cache_dir")"
output_dir="$(realpath -m -- "$output_dir")"
for directory in "$cache_dir" "$output_dir"; do
    case "$directory" in
        "$repo_root/logs"/*) ;;
        *) echo "Cache and output directories must be inside $repo_root/logs." >&2; exit 2 ;;
    esac
done
runtime_dirs=("$runtime"/{cache,config,state,data,matplotlib,pycache,torchrun})
runtime_dirs+=("$runtime/cache"/{torch,cuda,torchinductor,triton,huggingface,numba})
for directory in "${runtime_dirs[@]}"; do
    if [[ "$(realpath -m -- "$directory")" != "$directory" ]]; then
        echo "Runtime path must resolve to $directory." >&2
        exit 2
    fi
done
mkdir -p "${runtime_dirs[@]}"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_STATE_HOME="$runtime/state" XDG_DATA_HOME="$runtime/data"
export MPLCONFIGDIR="$runtime/matplotlib" TORCH_HOME="$runtime/cache/torch"
export CUDA_CACHE_PATH="$runtime/cache/cuda" PYTHONPYCACHEPREFIX="$runtime/pycache"
export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torchinductor" TRITON_CACHE_DIR="$runtime/cache/triton"
export HF_HOME="$runtime/cache/huggingface" NUMBA_CACHE_DIR="$runtime/cache/numba"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GDAL_PAM_ENABLED=NO
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python_bin=/root/miniconda3/envs/riskplanner/bin/python
for mode in "${cache_modes[@]}"; do
    "$python_bin" -B -m navsim.agents.riskplanner.cache_builder \
        --cache-dir "$cache_dir" --mode "$mode" --gpus "$GPUS" \
        --batch-size "$CACHE_BATCH_SIZE" --num-workers "$CACHE_WORKERS" "${perception_flags[@]}"
done

checkpoints=()
for variant in "${variants[@]}"; do
    last_checkpoint="$output_dir/$variant/checkpoints/last.ckpt"
    best_checkpoint="$output_dir/$variant/checkpoints/best.ckpt"
    if [[ -f "$last_checkpoint" ]]; then
        echo "Skipping $variant training and reusing checkpoints in $output_dir/$variant/checkpoints."
    else
        CUDA_VISIBLE_DEVICES="$GPUS" "$python_bin" -B -m torch.distributed.run \
            --standalone --nproc_per_node="$num_gpus" --log-dir "$runtime/torchrun" --no-python \
            "$python_bin" -B -m navsim.planning.script.run_riskplanner_ablation \
            --variant "$variant" --cache-dir "$cache_dir" --output-dir "$output_dir/$variant" \
            --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --num-workers "$NUM_WORKERS" "${train_flags[@]}"
    fi
    case "$EVAL_CHECKPOINT" in
        last) checkpoints+=("$variant=$last_checkpoint") ;;
        best|both)
            if [[ ! -f "$best_checkpoint" && -f "$last_checkpoint" ]]; then
                echo "Using $last_checkpoint for $variant evaluation because best.ckpt is missing."
                checkpoints+=("$variant=$last_checkpoint")
            else
                checkpoints+=("$variant=$best_checkpoint")
                if [[ "$EVAL_CHECKPOINT" == both ]]; then
                    checkpoints+=("${variant}_last=$last_checkpoint")
                fi
            fi
            ;;
    esac
done

"$python_bin" -B tools/run_riskplanner_ablation_pdms.py \
    --checkpoints "${checkpoints[@]}" --split "${pdms_splits[@]}" --gpus "$GPUS" --batch-size 32 --cpu-workers 32 \
    --cache-dir "$cache_dir" --output-dir "$output_dir/pdms_$EVAL_CHECKPOINT" "${perception_flags[@]}"

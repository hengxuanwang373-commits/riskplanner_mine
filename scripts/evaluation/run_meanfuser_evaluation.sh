#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-$(cd -- "$script_dir/../../.." && pwd)}"
export NAVSIM_DEVKIT_ROOT="$NAVSIM_WORKSPACE/MeanFuser"
export OPENSCENE_DATA_ROOT="$NAVSIM_WORKSPACE/dataset"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${1:?Pass the index of one idle GPU}"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TZ=Asia/Hong_Kong

cd -- "$NAVSIM_DEVKIT_ROOT"
run_dir="$NAVSIM_DEVKIT_ROOT/test/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p -- test
mkdir -- "$run_dir"
mkdir -- "$run_dir/cache" "$run_dir/logs" "$run_dir/results"
exec > >(tee -a "$run_dir/logs/run.log") 2>&1
finish() {
    local status=$?
    if [[ -f "$run_dir/results/log.txt" ]]; then
        mv -- "$run_dir/results/log.txt" "$run_dir/logs/evaluation/log.txt"
    fi
    echo "$status" > "$run_dir/exit_status"
}
trap finish EXIT
echo "Run directory: $run_dir"

export NAVSIM_EXP_ROOT="$run_dir/results"
export NAVSIM_CACHE_ROOT="$run_dir/cache"
export NUPLAN_MAPS_ROOT="$NAVSIM_CACHE_ROOT/maps"
# nuPlan may create locks and derived layers in its map root.
cp -rL -- "$OPENSCENE_DATA_ROOT/maps" "$NUPLAN_MAPS_ROOT"

metric_source="${NAVTEST_METRIC_CACHE:-/data2_server8/zhangyijie/navsim_workspace/exp/metric_cache}"
metric_cache="$NAVSIM_CACHE_ROOT/navtest_v1_metric_cache"
ln -s -- "$metric_source" "$metric_cache"
feature_cache="$NAVSIM_CACHE_ROOT/navtest_v1_feature_cache"
checkpoint="$NAVSIM_DEVKIT_ROOT/exp/meanfuser_checkpoints/meanfuser_pdms_89.0.ckpt"

common=(
    train_test_split=navtest
    agent=meanfuser_agent
    experiment_name=meanfuser_navtest
    "cache_path=$feature_cache"
    +agent.config.image_pretrained=false
    worker=single_machine_thread_pool
    "worker.max_workers=${NAVTEST_CPU_WORKERS:-12}"
    worker.use_process_pool=true
    hydra.output_subdir=hydra
)

echo "Generating navtest feature and target caches"
python -u navsim/planning/script/run_dataset_caching.py "${common[@]}" \
    force_cache_computation=false \
    "output_dir=$run_dir/logs/caching" "hydra.run.dir=$run_dir/logs/caching"

echo "Evaluating navtest on GPU $CUDA_VISIBLE_DEVICES"
python -u navsim/planning/script/run_pdm_score_gpu_v1.py "${common[@]}" \
    "agent.checkpoint_path=$checkpoint" \
    "agent.config.output_dir=$run_dir/results" \
    agent.config.num_proposals=8 agent.config.noise_type=multi_gaussian \
    trainer.params.precision=32 trainer.params.strategy=auto +trainer.params.devices=1 \
    dataloader.params.batch_size=32 \
    "metric_cache_path=$metric_cache" \
    "output_dir=$run_dir/results" "hydra.run.dir=$run_dir/logs/evaluation"

#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
python_bin="${READ_PYTHON:-/root/miniconda3/envs/riskplanner/bin/python}"
exec "$python_bin" -B -u -m navsim.agents.read_plug_and_play.stage4_navtest_eval "$@"

#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
export GIT_OPTIONAL_LOCKS=0
branch="$(git branch --show-current)"
commit="$(git rev-parse --short=7 HEAD)"
if [[ "$branch" != '全量感知重训+规划0.8499' || "$commit" != '7032c19' ]]; then
    printf 'Expected branch 全量感知重训+规划0.8499 at 7032c19\n' >&2
    exit 1
fi
git diff --quiet
git diff --cached --quiet

export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$repo/logs/1209/tmp" TMP="$repo/logs/1209/tmp" TEMP="$repo/logs/1209/tmp"
export CUDA_VISIBLE_DEVICES=0,2,3,5 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python_bin=/root/miniconda3/envs/riskplanner/bin/python
reports="$repo/logs/1209/read_plug_and_play_v1/codex_reports"
mkdir -p "$reports"
runner=("$python_bin" -B navsim/planning/script/run_read_plug_and_play.py)

case "${1:-stage1}" in
    stage1)
        "${runner[@]}" snapshot-before
        "${runner[@]}" verify-before
        "$python_bin" -B -c 'from navsim.agents.read_plug_and_play.runtime import configure; configure(); import pytest; raise SystemExit(pytest.main(["-q", "-s", "-p", "no:cacheprovider", "test/test_read_plug_and_play_v1.py"]))' | tee "$reports/pytest.log"
        "$python_bin" -B -m navsim.agents.read_plug_and_play.aux_cache scales | tee "$reports/scales.log"
        "$python_bin" -B -m navsim.agents.read_plug_and_play.aux_cache masks 2>&1 | tee "$reports/mask_build.log"
        "$python_bin" -B -m navsim.agents.read_plug_and_play.aux_cache map 2>&1 | tee "$reports/map_build.log"
        "${runner[@]}" audit 2>&1 | tee "$reports/grad_audit.log"
        "${runner[@]}" verify-after
        "${runner[@]}" report
        ;;
    audit)
        "${runner[@]}" verify-before
        "${runner[@]}" audit 2>&1 | tee "$reports/grad_audit.log"
        "${runner[@]}" verify-after
        ;;
    *)
        printf 'Usage: %s [stage1|audit]\n' "$0" >&2
        exit 2
        ;;
esac

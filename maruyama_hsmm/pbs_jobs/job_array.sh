#!/bin/bash
#PBS -N hsmm_array
#PBS -J 1-32
#PBS -l select=1:ncpus=8
#PBS -l walltime=06:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate hsmm_env

echo "HOST=$(hostname)"
echo "PBS_ARRAY_INDEX=$PBS_ARRAY_INDEX"

# 号地8分割 × 年度4つ = 32ジョブ。2024年度は既に計算済みなので対象外。
# 85号地は2024年度分のみ別途(job_test_85.sh)計算済みで、他の年度はまだ未計算のため
# ここに含める。80〜84号地も2024年度分のみ別の(古い)スクリプトでローカル計算済みで、
# 他の年度は未計算のため8番目のグループとして追加。
# PBS_ARRAY_INDEXは1始まり: 1-8が2021年度、9-16が2022年度、17-24が2023年度、25-32が2025年度。
HOUSES_LIST=(
  "80,81,82,83,84"
  "85,92,93,94,95,96,97"
  "98,99,100,115,116,117,118"
  "119,120,121,122,123,124"
  "125,126,127,148,149,150"
  "152,153,154,155,156"
  "157,158,159,160,169,170"
  "171,172,173,174,175,176"
)
YEARS=(2021 2022 2023 2025)

N_HOUSE_GROUPS=${#HOUSES_LIST[@]}
IDX=$((PBS_ARRAY_INDEX - 1))
HOUSE_IDX=$((IDX % N_HOUSE_GROUPS))
YEAR_IDX=$((IDX / N_HOUSE_GROUPS))

HOUSES="${HOUSES_LIST[$HOUSE_IDX]}"
FISCAL_YEAR="${YEARS[$YEAR_IDX]}"
echo "FISCAL_YEAR=$FISCAL_YEAR"
echo "HOUSES=$HOUSES"

python ../hdphsmm_nmax_multi_resume.py --houses "$HOUSES" --fiscal-year "$FISCAL_YEAR"

#!/bin/bash
#PBS -N hsmm_array
#PBS -J 1-7
#PBS -l select=1:ncpus=20
#PBS -l walltime=06:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate hsmm_env

echo "HOST=$(hostname)"
echo "PBS_ARRAY_INDEX=$PBS_ARRAY_INDEX"

# PBS_ARRAY_INDEXは1始まり、bash配列は0始まりなので-1する
HOUSES_LIST=(
  "85,92,93,94,95,96,97"
  "98,99,100,115,116,117,118"
  "119,120,121,122,123,124"
  "125,126,127,148,149,150"
  "152,153,154,155,156"
  "157,158,159,160,169,170"
  "171,172,173,174,175,176"
)
HOUSES="${HOUSES_LIST[$((PBS_ARRAY_INDEX-1))]}"
echo "HOUSES=$HOUSES"

python ../hdphsmm_nmax_multi_resume.py --houses "$HOUSES"

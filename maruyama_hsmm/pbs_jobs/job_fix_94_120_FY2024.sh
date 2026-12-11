#!/bin/bash
#PBS -N hsmm_fix_94_120
#PBS -l select=1:ncpus=8
#PBS -l walltime=06:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate hsmm_env

echo "HOST=$(hostname)"
echo "PYTHON=$(which python)"
python --version

# 94号地・120号地の2024年度「水栓・シャワー」が計算し忘れられていたことが発覚したため、
# この2号地だけを対象に再実行する。他の項目は既存結果があるため自動スキップされ、
# 水栓・シャワーだけが新たに計算される。
python ../hdphsmm_nmax_multi_resume.py --houses "94,120" --fiscal-year 2024

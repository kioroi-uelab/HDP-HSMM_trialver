#!/bin/bash
#PBS -N hsmm_test_85
#PBS -l select=1:ncpus=20
#PBS -l walltime=06:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate hsmm_env

echo "HOST=$(hostname)"
echo "PYTHON=$(which python)"
python --version

python ../hdphsmm_nmax_multi_resume.py --houses "85"

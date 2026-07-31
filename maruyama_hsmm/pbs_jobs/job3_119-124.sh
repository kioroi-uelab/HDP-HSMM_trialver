#!/bin/bash
#PBS -N hsmm_job3_119-124
#PBS -l select=1:ncpus=4
#PBS -l walltime=06:00:00
#PBS -j oe

set -euo pipefail
cd "$PBS_O_WORKDIR"

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate hsmm_env

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1

echo "HOST=$(hostname)"
echo "PYTHON=$(which python)"
python --version

python ../hdphsmm_nmax_multi_resume.py --houses "119,120,121,122,123,124"

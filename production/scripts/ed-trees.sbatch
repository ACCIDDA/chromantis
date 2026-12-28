#!/bin/bash
#SBATCH --partition=jlessler
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $1 == prepare ]]; then
    .venv/bin/python -m chromantis.production.ed_trees prepare
else
    .venv/bin/python -m chromantis.production.ed_trees fit "$SLURM_ARRAY_TASK_ID"
fi

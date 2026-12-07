#!/usr/bin/env bash
#SBATCH --partition=jlessler
#SBATCH --nodelist=g1803jles02
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv/bin/python experiments/flu-source-experts-20261206/run.py "$1" --workers "${SLURM_CPUS_PER_TASK:-1}"

#!/usr/bin/env bash
#SBATCH --partition=jlessler
#SBATCH --nodelist=g1803jles02
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
.venv/bin/python experiments/flu-growth-20261206/replay.py --workers "${SLURM_CPUS_PER_TASK:-1}" --seasons "$@"

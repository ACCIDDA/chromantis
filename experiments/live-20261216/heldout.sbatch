#!/bin/bash
#SBATCH --job-name=live16-heldout
#SBATCH --partition=jlessler
#SBATCH --cpus-per-task=7
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/live-20261216
.venv/bin/python -u "$D/heldout.py" plan
.venv/bin/python -u "$D/heldout.py" rank

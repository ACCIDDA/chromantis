#!/bin/bash
#SBATCH --partition=jlessler
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python experiments/shared-wave-20261203/continue.py "${1:?stage}"

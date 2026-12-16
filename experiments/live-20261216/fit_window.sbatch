#!/bin/bash
#SBATCH --partition=jlessler
#SBATCH --job-name=live16-fit-window
#SBATCH --cpus-per-task=48
#SBATCH --mem=250G
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/live-20261216
.venv/bin/python -u "$D/fit_window.py" replay
.venv/bin/python -u "$D/fit_window.py" aggregate

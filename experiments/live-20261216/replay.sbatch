#!/bin/bash
#SBATCH --job-name=live16-replay
#SBATCH --partition=general
#SBATCH --cpus-per-task=12
#SBATCH --mem=58G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
models=(flusight covid rsv holidays shifted national neighbors b7)
exec .venv/bin/python -u experiments/live-20261216/replay.py "${models[$SLURM_ARRAY_TASK_ID]}" "$@"

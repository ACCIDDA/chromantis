#!/usr/bin/env bash
#SBATCH --partition=jlessler
#SBATCH --nodelist=g1803jles02
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1 PYTHONUNBUFFERED=1
root="$PWD/data/experiments/flu-production-future-signals-20261205/code"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python "${CHROMANTIS_FUTURE_SCORER:-$root/campaign/score_future.py}" --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"

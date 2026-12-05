#!/usr/bin/env bash
#SBATCH --partition=jlessler
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1 PYTHONUNBUFFERED=1
root="$PWD/data/experiments/flu-production-masked-signals-20261205/code"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python "$root/campaign/score.py" --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"

#!/usr/bin/env bash
#SBATCH --partition=jlessler
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
experiment=${1:-flu-shared-wave-20261203}
if (( $# )); then shift; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1
export PYTHONPATH="$PWD/data/experiments/$experiment/code/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m chromantis.experiment.planner status -e "$experiment"
.venv/bin/python experiments/shared-wave-20261203/score.py --experiment "$experiment" "$@"
.venv/bin/python -m chromantis.experiment.planner rank -e "$experiment" --allow-incomplete --no-report

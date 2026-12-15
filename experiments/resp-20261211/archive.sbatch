#!/bin/bash
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1
selector=(--seeds "$SLURM_ARRAY_TASK_ID")
if [[ ${REPLAY_BY_RUN:-0} == 1 ]]; then
    selector=(--run-index "$SLURM_ARRAY_TASK_ID")
fi
for study in "$@"; do
    .venv/bin/python -m chromantis.experiment.planner replay -e "$study" --inputs "${REPLAY_INPUTS:-archived}" --device cpu "${selector[@]}"
done

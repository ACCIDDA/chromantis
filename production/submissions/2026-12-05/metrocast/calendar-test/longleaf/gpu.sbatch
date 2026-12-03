#!/bin/bash
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
# Calendar-off test (2 Dec 2026), on the regular L40 partition because the FluSight runs hold the jlessler GPUs.
# Same dispatcher as scripts/jlessler.sbatch: sbatch --job-name=NAME --array=0-1 gpu.sbatch NAME
set -euo pipefail
e=${1:?experiment}; shift
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/data/experiments/$e/code/src"
.venv/bin/python -m chromantis.experiment.dispatch -e "$e" --lanes ${LANES:-8} "$@"

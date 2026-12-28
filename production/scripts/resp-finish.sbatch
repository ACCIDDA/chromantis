#!/bin/bash
#SBATCH --job-name=resp-finish
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
day=${1:?Wednesday issuance}
hubs=(flusight covid rsv)
hub=${hubs[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python production/scripts/resp_round.py "$day" "$hub"
O=production/output/live-${day//-/}
.venv/bin/python -m chromantis.production intervals "$O"/review/"$hub"/*Chromantis.csv --median-csv "$O/$hub-previous.csv" --labels "Current" --median-labels "Prior method"

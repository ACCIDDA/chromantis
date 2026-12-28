#!/bin/bash
#SBATCH --job-name=resp-replay
#SBATCH --partition=general
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
day=${1:?Wednesday issuance}
P=data/operational-${day//-/}/processed/panel-coverage.npz
O=production/output/live-${day//-/}
case "$SLURM_ARRAY_TASK_ID" in
  0) exec .venv/bin/python -m chromantis.production.season_peak --checkpoints data/production-fits/peak-production-20261014 \
            --dataset "$P" --issuance "$day" --samples 6000 --out "$O/peak";;
  1) release=b7-cs050;;
  2) release=live16-holidays;;
  3) release=covid-blend-20261202;;
  4) release=rsv-four-cs050;;
  5) release=flu-paths-1226;;
esac
.venv/bin/python production/scripts/replay_release.py "$release" "$P" "$day" "$O"

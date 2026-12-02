#!/bin/bash
#SBATCH --job-name=crs-1202
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 2 Dec issuance (reference date 5 Dec), COVID and RSV. COVID: covid-blend-20261202 (user decision of 2 Dec) on the
# coverage panel built for FluSight this week; RSV: rsv-four-cs050 unchanged, on panel-rsv.npz built here.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
export PYTHONPATH=src
R=data/operational-20261202
PC=$R/processed/panel-coverage.npz
PR=$R/processed/panel-rsv.npz
.venv/bin/python -m chromantis.dataset.build build --data-root $R --spec datasets/respiratory-us-weekly-rsv.json \
  --workers 8 --output $PR > $R/build-rsv.log 2>&1 || { echo "FAILED build rsv"; exit 1; }
sha256sum $PC $PR
.venv/bin/python -m chromantis.production run --release production/releases/rsv-four-cs050.json --dataset $PR \
  --issuance 2026-12-02 --jobs 8 --samples > production/output/2026-12-02/rsv-four-cs050.log 2>&1 && echo "DONE rsv" || echo "FAILED rsv" &
.venv/bin/python -m chromantis.production run --release production/releases/covid-blend-20261202.json --dataset $PC \
  --issuance 2026-12-02 --jobs 40 --samples > production/output/2026-12-02/covid-blend-20261202.log 2>&1 && echo "DONE covid" || echo "FAILED covid"
wait

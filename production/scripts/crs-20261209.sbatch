#!/bin/bash
#SBATCH --job-name=crs-1209
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodelist=g1803jles01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 9 Dec issuance (reference date 12 Dec), COVID and RSV, same releases as 5 Dec. COVID: covid-blend-20261202 on the
# coverage panel that flu-20261209.sbatch builds (waits for it: the flu runs start only once both panels are built).
# RSV: rsv-four-cs050 on panel-rsv.npz built here once the login-node pull has finished its last source.
# --no-pending: gh is not installed on Longleaf (the 2 Dec run failed at the peer step without it).
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
export PYTHONPATH=src
R=data/operational-20261209
PC=$R/processed/panel-coverage.npz
PR=$R/processed/panel-rsv.npz
O=production/output/2026-12-09
mkdir -p $O
until grep -q '"dataset_key": "delphi_nwss_aux"' $R/pull.log; do sleep 30; done
.venv/bin/python -m chromantis.dataset.build build --data-root $R --spec datasets/respiratory-us-weekly-rsv.json \
  --workers 8 --output $PR > $R/build-rsv.log 2>&1 || { echo "FAILED build rsv"; exit 1; }
sha256sum $PR
.venv/bin/python -m chromantis.production run --release production/releases/rsv-four-cs050.json --dataset $PR \
  --issuance 2026-12-09 --jobs 8 --samples --no-pending > $O/rsv-four-cs050.log 2>&1 && echo "DONE rsv" || echo "FAILED rsv" &
until [ -e $O/b7-cs050.log ]; do sleep 30; done  # flu job: both panels built
sha256sum $PC
.venv/bin/python -m chromantis.production run --release production/releases/covid-blend-20261202.json --dataset $PC \
  --issuance 2026-12-09 --jobs 38 --samples --no-pending > $O/covid-blend-20261202.log 2>&1 && echo "DONE covid" || echo "FAILED covid"
wait; echo ALL DONE

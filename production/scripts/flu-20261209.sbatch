#!/bin/bash
#SBATCH --job-name=flu-1209
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodelist=g1803jles02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 9 Dec issuance (reference date 12 Dec). Submitted model as on 5 Dec: masked A without calendar inputs, trees at
# half strength (masked-a-cal0-cs050-20261202), coverage panel. For comparison: masked A with calendar (coverage
# panel) and B7 at half strength (B7 scored best of our versions on the 5 Dec week). Peak8 for the peak targets.
# Waits for the login-node pull (data/operational-20261209/pull.log) to finish its last source.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
R=data/operational-20261209
P=$R/processed/panel.npz
PC=$R/processed/panel-coverage.npz
O=production/output/2026-12-09
mkdir -p $O
until grep -q '"dataset_key": "delphi_nwss_aux"' $R/pull.log; do sleep 30; done
.venv/bin/python -m chromantis.dataset.build nwss-indices --data-root $R > $R/nwss-indices.log 2>&1 || { echo "FAILED nwss-indices"; exit 1; }
.venv/bin/python -m chromantis.dataset.build build --data-root $R --workers 8 --output $P > $R/build.log 2>&1 || { echo "FAILED build"; exit 1; }
.venv/bin/python -m chromantis.dataset.build build --data-root $R --spec datasets/respiratory-us-weekly-coverage.json \
  --workers 8 --output $PC > $R/build-coverage.log 2>&1 || { echo "FAILED build coverage"; exit 1; }
sha256sum $P $PC
.venv/bin/python -m chromantis.production.season_peak --checkpoints data/production-fits/peak-production-20261014 \
  --dataset $P --issuance 2026-12-09 --samples 6000 --out $O/peak-production-20261014 > $O/peak.log 2>&1 && echo "DONE peak" &
.venv/bin/python -m chromantis.production run --release production/releases/b7-cs050.json --dataset $P \
  --issuance 2026-12-09 --jobs 6 --no-plots > $O/b7-cs050.log 2>&1 && echo "DONE b7-cs050" || echo "FAILED b7-cs050" &
.venv/bin/python -m chromantis.production run --release production/releases/masked-a-20261122.json --dataset $PC \
  --issuance 2026-12-09 --jobs 16 --no-plots > $O/masked-a-20261122.log 2>&1 && echo "DONE masked-a" || echo "FAILED masked-a" &
.venv/bin/python -m chromantis.production run --release production/releases/masked-a-cal0-cs050-20261202.json --dataset $PC \
  --issuance 2026-12-09 --jobs 16 --no-pending > $O/masked-a-cal0-cs050-20261202.log 2>&1 && echo "DONE cal0-cs050" || echo "FAILED cal0-cs050"
wait; echo ALL DONE

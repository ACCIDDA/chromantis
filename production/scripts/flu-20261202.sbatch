#!/bin/bash
#SBATCH --job-name=flu-1202
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodelist=g1803jles02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 2 Dec issuance (reference date 5 Dec): masked A on the coverage panel, B7 at half strength for comparison, Peak8 peak targets.
# Wastewater, ILINet and lab positivity are pulled before the build this week, so the panels carry the newest reports.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
R=data/operational-20261202
P=$R/processed/panel.npz
PC=$R/processed/panel-coverage.npz
O=production/output/2026-12-02
mkdir -p $O
.venv/bin/python -m chromantis.dataset.build nwss-indices --data-root $R > $R/nwss-indices.log 2>&1 || { echo "FAILED nwss-indices"; exit 1; }
.venv/bin/python -m chromantis.dataset.build build --data-root $R --workers 8 --output $P > $R/build.log 2>&1 || { echo "FAILED build"; exit 1; }
.venv/bin/python -m chromantis.dataset.build build --data-root $R --spec datasets/respiratory-us-weekly-coverage.json \
  --workers 8 --output $PC > $R/build-coverage.log 2>&1 || { echo "FAILED build coverage"; exit 1; }
sha256sum $P $PC
.venv/bin/python -m chromantis.production.season_peak --checkpoints data/production-fits/peak-production-20261014 \
  --dataset $P --issuance 2026-12-02 --samples 6000 --out $O/peak-production-20261014 > $O/peak.log 2>&1 && echo "DONE peak" &
.venv/bin/python -m chromantis.production run --release production/releases/b7-cs050.json --dataset $P \
  --issuance 2026-12-02 --jobs 8 --no-plots > $O/b7-cs050.log 2>&1 && echo "DONE b7-cs050" || echo "FAILED b7-cs050"
.venv/bin/python -m chromantis.production run --release production/releases/masked-a-20261122.json --dataset $PC \
  --issuance 2026-12-02 --jobs 40 --no-pending --compare-csv $O/b7-cs050/2026-12-05-ACCIDDA-Chromantis.csv \
  > $O/masked-a-20261122.log 2>&1 && echo "DONE masked-a" || echo "FAILED masked-a"
wait; echo ALL DONE

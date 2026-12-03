#!/bin/bash
#SBATCH --job-name=flu-1202d
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 2 Dec issuance (reference date 5 Dec): masked A refit without 2022-23 (user, 2 Dec), on the coverage panel of the 2 Dec reports.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
PC=data/operational-20261202/processed/panel-coverage.npz
O=production/output/2026-12-02
.venv/bin/python production/scripts/make_release_from_experiment.py flu-s-d23-release masked-a-no2223-20261202 problems/us-flu-production-coverage-no2223.json \
  "Masked candidate A without the 2022-23 season (user, 2 December 2026): the same three recipes refit on 2023-24 through 2025-26 only." \
  > production/releases/masked-a-no2223-20261202.json || { echo "FAILED release"; exit 1; }
.venv/bin/python -m chromantis.production run --release production/releases/masked-a-no2223-20261202.json --dataset $PC \
  --issuance 2026-12-02 --jobs 40 --no-pending \
  > $O/masked-a-no2223-20261202.log 2>&1 && echo "DONE no2223" || echo "FAILED no2223"
echo ALL DONE

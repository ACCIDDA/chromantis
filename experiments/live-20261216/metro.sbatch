#!/bin/bash
#SBATCH --job-name=live16-metro
#SBATCH --partition=general
#SBATCH --cpus-per-task=16
#SBATCH --mem=42G
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export PYTHONPATH=src:scripts OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
O=$PWD/production/output/live-20261216/metro
LL=$(dirname "$PWD")
REF=2026-12-19
mkdir -p "$O"/{winner,fullseason,california}
cd "$LL/metrocast-20261019"
R=data/metrocast-20261216
mkdir -p "$R/source"
cp "$O"/source/{commit.json,latest-data.csv,time-series.csv,locations.csv,tasks.json} "$R/source/"
.venv/bin/python scripts/build_metrocast.py --root "$R" --truth-day 2026-12-16
common=(--reference "$REF" --tasks "$R/source/tasks.json" --panel "$R/panel.npz")
.venv/bin/python scripts/metrocast_submit_export.py -e metrocast-submit-winner --name cv_winner_r010_c08 "${common[@]}" --out "$O/winner/$REF-ACCIDDA-Chromantis.parquet"
.venv/bin/python scripts/metrocast_submit_export.py -e metrocast-submit-fullseason --name full_season_finalist_1 "${common[@]}" --weeks 27 --out "$O/fullseason/$REF-ACCIDDA-Chromantis-fullseason.parquet"
# Isolate the California script's fixed relative paths, keeping earlier panels intact.
CA=$LL/metrocast-ca-20261109
mkdir -p "$O/ca-run/data/metrocast-california/source" "$O/ca-run/data/metrocast/source"
cd "$O/ca-run"
for f in .venv scripts src problems datasets data/experiments; do ln -sfn "$CA/$f" "$f"; done
mkdir -p data/processed
cp "$CA/data/processed/historical_ili.npz" data/processed/
cp "$O"/source/{tasks.json,locations.csv} data/metrocast/source/
S=data/metrocast-california/source
cp "$CA"/"$S"/*_flu_data_share_* "$S/"
cp "$O/source/latest-data.csv" "$S/hub-latest-data.csv"
cp "$O/source/ca-rv-dashboard.csv" "$S/"
.venv/bin/python scripts/build_metrocast_california.py
.venv/bin/python scripts/export_metrocast_california.py -e metrocast-ca-prod \
  --recipes wide_cov_tp_state_ed_raw ref_wide wide_path ref_log1p ref_path ref_ili log1p_cov_tp_state cov_tp_growth_drop0.25 wide_log1p \
  --reference "$REF" --anchor 1 --growth "$(cat "$O/growth.txt")" --out "$O/california/$REF-california.parquet"

#!/bin/bash
#SBATCH --job-name=ebola-variants
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
# Forecast-step tests on the six replayed BDBV rounds (reference dates 31 Oct - 5 Dec, 22 Dec 2026).
# Every variant starts from the same saved sitrep nowcast draws and panel of each round (SRC, made by
# ebola_replay.sbatch); only the training of the 12 models (3 recipes x 4 seeds) changes.
# Array element = variant * 6 + round.   sbatch --array=0-173 scripts/ebola_variants.sbatch
set -euo pipefail
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
releases=(2026-10-24 2026-11-01 2026-11-08 2026-11-15 2026-11-22 2026-11-29)
forecasts=(2026-10-27 2026-11-03 2026-11-10 2026-11-17 2026-11-24 2026-12-01)
# name|fit options
variants=(
  "base|--input-noise 0.5"
  "noise0|--input-noise 0"
  "noise025|--input-noise 0.25"
  "behind3|--input-noise 0.5 --train-behind 3"
  "behind3_noise0|--input-noise 0 --train-behind 3"
  "lookback10|--input-noise 0.5 --recipe-extra lookback=10"
  "lookback4|--input-noise 0.5 --recipe-extra lookback=4"
  "nogrowthanchor|--input-noise 0.5 --recipe-extra growth_anchor=0"
  "epochs60|--input-noise 0.5 --recipe-extra epochs=60"
  "bdbv_only|--input-noise 0.5 --bdbv-only"
  "bdbv_only_noise0|--input-noise 0 --bdbv-only"
  "bdbv_only_behind3|--input-noise 0.5 --bdbv-only --train-behind 3"
  "noise075|--input-noise 0.75"
  "noise1|--input-noise 1"
  "noise15|--input-noise 1.5"
  "noise2|--input-noise 2"
  "noise3|--input-noise 3"
  "noise1_bias01|--input-noise 1 --noise-bias 0.1"
  "noise1_bias02|--input-noise 1 --noise-bias 0.2"
  "noise2_bias01|--input-noise 2 --noise-bias 0.1"
  "noise2_bias02|--input-noise 2 --noise-bias 0.2"
  "noise1_spread|--input-noise 1 --noise-spread"
  "noise2_spread|--input-noise 2 --noise-spread"
  "noise2_bias005|--input-noise 2 --noise-bias 0.05"
  "noise25_bias01|--input-noise 2.5 --noise-bias 0.1"
  "noise2_bias015|--input-noise 2 --noise-bias 0.15"
  "noise25_bias03|--input-noise 2.5 --noise-bias 0.3"
  "noise2_bias03|--input-noise 2 --noise-bias 0.3"
  "noise25_bias02|--input-noise 2.5 --noise-bias 0.2"
)
v=${variants[$((SLURM_ARRAY_TASK_ID / 6))]} i=$((SLURM_ARRAY_TASK_ID % 6))
name=${v%%|*} opts=${v#*|}
r=${releases[$i]} f=${forecasts[$i]}
src=${SRC:-data/ebola/replay}/$r
out=${ROOT:-data/ebola/variants}/$name/$r
mkdir -p $out/sitrep
cp -n $src/sitrep/draws-sitrep-$r.npz $out/sitrep/
round=(--release $r --forecast-date $f --panel $src/panel --hub ${HUB:-hub})
for recipe in top035_r020_child09 top004_r026_child20 top045_r017_child03; do
  .venv/bin/python scripts/ebola_project.py fit --recipe $recipe --seeds 42 43 44 45 "${round[@]}" --out $out/sitrep \
    --nowcast sitrep --device cuda $opts &
done
wait
.venv/bin/python scripts/ebola_project.py merge "${round[@]}" --out $out/sitrep --nowcast sitrep

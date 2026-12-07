#!/bin/bash
#SBATCH --job-name=ebola-replay
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
# Replay one past BDBV round end to end with today's pipeline (array element = round):
# panel built from the hub release the round used, the 12 fits (3 recipes x 4 seeds) retrained on it,
# each fit sampled from both nowcasts' draws (sitrep and mix), then one hub file per nowcast.
#   sbatch --array=0-5 scripts/ebola_replay.sbatch          # scored with: python scripts/ebola_replay.py
set -euo pipefail
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
releases=(2026-10-24 2026-11-01 2026-11-08 2026-11-15 2026-11-22 2026-11-29)
forecasts=(2026-10-27 2026-11-03 2026-11-10 2026-11-17 2026-11-24 2026-12-01)   # the forecast_date of our file that round
r=${releases[$SLURM_ARRAY_TASK_ID]} f=${forecasts[$SLURM_ARRAY_TASK_ID]}
out=${ROOT:-data/ebola/replay}/$r
hub=${HUB:-hub}
round=(--release $r --forecast-date $f --panel $out/panel --hub $hub)
.venv/bin/python scripts/build_ebola.py --release $r --out $out/panel --hub $hub > /dev/null
for recipe in top035_r020_child09 top004_r026_child20 top045_r017_child03; do
  .venv/bin/python scripts/ebola_project.py fit --recipe $recipe --seeds 42 43 44 45 "${round[@]}" --out $out \
    --nowcast sitrep mix --device cuda --input-noise 0.5
done
for n in sitrep mix; do
  .venv/bin/python scripts/ebola_project.py merge "${round[@]}" --out $out/$n --nowcast $n
done

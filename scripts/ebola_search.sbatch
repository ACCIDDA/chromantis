#!/bin/bash
#SBATCH --job-name=ebola-search
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%A_%a.log
# Architecture search on the six replayed BDBV rounds (reference dates 31 Oct - 5 Dec), 22 Dec 2026.
# Array element = candidate (its index in CANDIDATES, a JSON {name: recipe string}); the candidate is
# trained once per round (SEEDS, default 42) on the panel of the release that round used, with FIT_OPTS
# (default: input noise 0.5, training through 5 weeks before the last data week, as in production),
# and sampled from that round's saved sitrep nowcast draws (SRC, made by ebola_replay.sbatch).
#   CANDIDATES=experiments/ebola-search-20261222/candidates.json sbatch --array=0-53 scripts/ebola_search.sbatch
#   scored with: python scripts/ebola_search.py
set -euo pipefail
export PYTHONPATH=$PWD/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
releases=(2026-10-24 2026-11-01 2026-11-08 2026-11-15 2026-11-22 2026-11-29)
forecasts=(2026-10-27 2026-11-03 2026-11-10 2026-11-17 2026-11-24 2026-12-01)
read name recipe < <(.venv/bin/python -c "import json,sys; c=json.load(open('$CANDIDATES'))['candidates']; n=list(c)[$SLURM_ARRAY_TASK_ID]; print(n, c[n])")
for i in 0 1 2 3 4 5; do
  r=${releases[$i]} f=${forecasts[$i]} src=${SRC:-data/ebola/replay}/${releases[$i]}
  out=${ROOT:-data/ebola/search}/$name/$r
  mkdir -p $out
  cp -n $src/sitrep/draws-sitrep-$r.npz $out/
  round=(--release $r --forecast-date $f --panel $src/panel --hub ${HUB:-hub} --out $out --nowcast sitrep)
  ( .venv/bin/python scripts/ebola_project.py fit --recipe $name --recipe-string "$recipe" --seeds ${SEEDS:-42} "${round[@]}" \
      --device cuda ${FIT_OPTS:---input-noise 0.5} && .venv/bin/python scripts/ebola_project.py merge "${round[@]}" ) > $out/log.txt 2>&1 &
done
wait
grep -L 'rows,' ${ROOT:-data/ebola/search}/$name/*/log.txt || true

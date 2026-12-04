#!/usr/bin/env bash
# Longleaf manager. One 15-minute smoke allocation + one 13h45 main allocation.
# Both request exactly one L40: maximum combined allocation is 14 GPU-hours.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
study=experiments/shared-wave-20261203
experiment=flu-shared-wave-20261203
planner=(.venv/bin/python -m chromantis.experiment.planner)
case "${1:-}" in
  plan)
    for phase in smoke study; do
      name=$experiment
      [[ $phase == smoke ]] && name=$experiment-smoke
      "${planner[@]}" plan -e "$name" --problem problems/us-flu-forward-2025-26-archived-coverage.json \
        --study "$study/$phase.json" --device cuda
    done ;;
  smoke|launch)
    name=$experiment
    limit=13:45:00
    if [[ $1 == smoke ]]; then name=$experiment-smoke; limit=00:15:00; fi
    record=data/experiments/$name/slurm-jobid
    if [[ -e $record ]]; then echo "Already submitted: $(cat "$record"). Inspect status/accounting before extending the budget." >&2; exit 1; fi
    mkdir -p output/slurm
    job=$(NTFY=0 LANES=4 sbatch --parsable --job-name="$name" --array=0-0 --time="$limit" \
      --export=ALL,NTFY=0,LANES=4 scripts/jlessler.sbatch "$name")
    printf '%s\n' "$job" > "$record"
    echo "Submitted $name as $job (one GPU, $limit maximum)"
    score=$(sbatch --parsable --job-name="$name-score" --dependency="afterany:$job" \
      experiments/shared-wave-20261203/score.sbatch "$name")
    printf '%s\n' "$score" > "data/experiments/$name/score-jobid"
    echo "Queued CPU diagnostics and ranking as $score"
    "${planner[@]}" status -e "$name" ;;
  status)
    for name in "$experiment-smoke" "$experiment"; do
      "${planner[@]}" status -e "$name"
      if [[ -f data/experiments/$name/slurm-jobid ]]; then
        job=$(cat "data/experiments/$name/slurm-jobid")
        sacct -j "$job" --format=JobID,JobName%35,State,Elapsed,AllocTRES%55
      fi
    done ;;
  rank)
    "${planner[@]}" rank -e "$experiment" --allow-incomplete --no-report
    if [[ -f output/$experiment/summary.csv ]]; then cat "output/$experiment/summary.csv"; fi ;;
  *) echo "Usage: $0 {plan|smoke|launch|status|rank}" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Run in the Longleaf tapestry checkout. The other four checkpoints are in the November campaign.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
experiment=flu-timing-frozen24
planner=(.venv/bin/python -m chromantis.experiment.planner)
case "${1:-}" in
  plan)
    "${planner[@]}" plan -e "$experiment" --problem problems/us-flu-forward-2024-25-finalized-coverage.json \
      --study experiments/flu-search-20261120/inseason.json --seeds 44 45 --device cuda ;;
  fit)
    sbatch --job-name="$experiment" --array=0-0 scripts/jlessler.sbatch "$experiment" ;;
  replay)
    sbatch --job-name=flu-timing-score --partition=jlessler --cpus-per-task=2 --mem=12G --time=00:30:00 \
      --output=output/slurm/%x-%j.log \
      --wrap='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/frozen-timing-20261203/replay.py' ;;
  status)
    "${planner[@]}" status -e "$experiment"
    squeue -u "$USER" --name=flu-timing-score ;;
  rank)
    .venv/bin/python -c 'import pandas as pd; d=pd.read_csv("output/frozen-timing-20261203/ranking.csv"); print(d[d.period=="All"].to_string(index=False))' ;;
  *) echo "Usage: $0 {plan|fit|replay|status|rank}" >&2; exit 2 ;;
esac

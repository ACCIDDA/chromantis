#!/bin/bash
# Run in the Longleaf tapestry checkout. Launch actions are separate from readouts.
set -euo pipefail
P=.venv/bin/python
D=experiments/live-20261216
export PYTHONPATH=src
case "${1:-status}" in
plan)
$P -m chromantis.experiment.planner plan -e live16-flu --problem problems/us-flu-production-coverage.json --study $D/live16-flu.json --device cuda
$P -m chromantis.experiment.planner plan -e live16-gru --problem problems/us-respiratory-joint-production-coverage.json --study $D/live16-gru.json --device cuda
;;
launch)
LANES=4 GPUS=2 NTFY=0 sbatch --job-name=live16-flu --array=0-1 --time=05:00:00 scripts/jlessler.sbatch live16-flu
LANES=2 GPUS=4 NTFY=0 sbatch --job-name=live16-gru --array=0-1 --time=06:00:00 scripts/jlessler.sbatch live16-gru
LANES=4 GPUS=4 NTFY=0 sbatch --job-name=live16-gru --array=0-1 --time=06:00:00 --nodelist=g1803jles02 scripts/jlessler.sbatch live16-gru
;;
extend)
# Additional workers on the existing December 16 plan. Update the dependent replay after submission.
X=$(NTFY=0 LANES=2 GPUS=14 sbatch --parsable --array=0-7 -p l40-gpu --qos=gpu_access --job-name=live16-gru-extra --gres=gpu:1 -c 4 --mem=36G --time=05:00:00 -o 'output/slurm/%x-%A_%a.log' --wrap='bash scripts/jlessler.sbatch live16-gru')
echo "$X"
Y=$(NTFY=0 LANES=2 GPUS=14 sbatch --parsable --dependency=afterok:13448827 --kill-on-invalid-dep=yes --array=0-1 --job-name=live16-gru-next --time=05:00:00 scripts/jlessler.sbatch live16-gru)
echo "$Y"
scontrol update JobId=13449446 Dependency="afterok:13448828:13448829:$X:$Y"
squeue -ah -j "13449446,$X,$Y" -o "%i %j %T %R %E"
;;
status)
squeue -ah -u "$USER" -o "%i %j %T %M %R" | grep live16 || true
for e in live16-flu live16-gru; do "$P" -m chromantis.experiment.planner status -e "$e"; done
;;
rank)
# These are production fits. Use the paired reported outcomes to rank the actual releases.
for e in live16-flu live16-gru; do "$P" -m chromantis.experiment.planner rank -e "$e" --no-report || echo "No production fold scores for $e"; done
bash "$D/rank.sh" flusight covid rsv
;;
plan-replay)
shift
for key in flusight covid rsv holidays shifted national neighbors b7; do "$P" "$D/replay.py" "$key" --plan "$@"; done
;;
replay)
sbatch --array=0-7 "$D/replay.sbatch"
;;
today)
sbatch --array=0-7 "$D/replay.sbatch" --today
;;
metro)
sbatch "$D/metro.sbatch"
;;
*) echo 'Choose plan, launch, extend, status, rank, plan-replay, replay, today or metro'; exit 2;;
esac

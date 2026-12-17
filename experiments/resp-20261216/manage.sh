#!/bin/bash
# Run from the Longleaf tapestry checkout. Each experiment has its own pinned code and panel.
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
P=(.venv/bin/python -m chromantis.experiment.planner)
action=${1:?plan, launch, status or rank}
shift
if (( ! $# )); then set -- rp16-flu rp16-joint; fi
previous=${AFTER:-}
if [[ $action == launch ]]; then
    active=$(squeue -a -h -u "$USER" -o '%j')
    for e in "$@"; do
        if grep -Eq "^$e(-archive|-reported-rank|-archived-rank)?$" <<< "$active"; then
            echo "$e already has active jobs. Check status before resubmitting." >&2
            exit 1
        fi
    done
fi
for e in "$@"; do
    workers=6; gpu=(--partition=jlessler --qos=normal --cpus-per-task=12 --mem=110G)
    case "$e" in
        rp16-flu) problem=us-flu-short-term-coverage; lanes=4; hours=8;;
        rp16-flu-changes|rp16-flu-sources|rp16-flu-waves|rp16-flu-confirm|rp16-flu-delays)
            problem=us-flu-short-term-coverage; lanes=3; hours=8; workers=4
            gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=6 --mem=48G);;
        rp16-joint) problem=us-respiratory-joint-short-term-coverage; lanes=3; hours=44;;
        rp16-cross) problem=us-respiratory-joint-short-term-coverage; lanes=3; hours=14;;
        rp16-covid-paths|rp16-covid-outages|rp16-rsv-paths)
            disease=${e#rp16-}
            problem=us-${disease%%-*}-short-term-coverage; lanes=2; hours=12; workers=4
            gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=4 --mem=36G);;
        *) exit 2;;
    esac
    case "$action" in
        plan)
            if [[ -f data/experiments/$e/jobs.csv ]]; then
                cmp "$D/$e.json" "data/experiments/$e/study.json"
                echo "Keeping existing plan for $e"
            else
                "${P[@]}" plan -e "$e" --problem "problems/$problem.json" --study "$D/$e.json" --device cuda
            fi;;
        launch)
            test -s "data/experiments/$e/jobs.csv"
            count=$(.venv/bin/python -c "
from chromantis.experiment.planner import read_jobs
from pathlib import Path
print(sum(len(job['seeds']) for job in read_jobs(Path('data/experiments/$e'))))")
            deps=()
            if [[ -n $previous ]]; then deps=(--dependency="afterany:$previous"); fi
            deadline=2026-12-19T12:00:00
            fit=$(LANES=$lanes GPUS=$workers NTFY=0 sbatch --parsable "${deps[@]}" \
                --deadline="$deadline" --time="$hours:00:00" --job-name="$e" --array="0-$((workers-1))" \
                "${gpu[@]}" --gres=gpu:1 --nodes=1 \
                --output=output/slurm/%x-%A_%a.log \
                --wrap="bash scripts/jlessler.sbatch $e --retry-failed")
            echo "$e train ${fit%%;*}"
            if [[ -n $previous && ${FOLLOW_ARRAY:-0} == 1 ]]; then
                for ((i=0; i<workers; i++)); do
                    scontrol update JobId="${fit%%;*}_$i" Dependency="afterany:${previous}_$i" ||
                        echo "Worker $i still depends on the full array" >&2
                done
            fi
            previous=${fit%%;*}
            replay=$(REPLAY_BY_RUN=1 sbatch --parsable --dependency="afterok:$previous" \
                --kill-on-invalid-dep=yes --deadline="$deadline" --time=04:00:00 --mem=10G \
                --job-name="$e-archive" --array="0-$((count-1))%48" \
                experiments/resp-20261211/archive.sbatch "$e")
            echo "$e archived reports $replay"
            for inputs in reported archived; do
                parent=$previous
                if [[ $inputs == archived ]]; then parent=${replay%%;*}; fi
                job=$(sbatch --parsable --partition=general --dependency="afterok:$parent" \
                    --kill-on-invalid-dep=yes --deadline="$deadline" --time=03:00:00 --mem=48G \
                    --job-name="$e-$inputs-rank" --output=output/slurm/%x-%j.log \
                    --wrap="bash $D/manage.sh rank-$inputs $e")
                echo "$e $inputs ranking $job"
            done;;
        status)
            squeue -a -u "$USER" -h -o '%i %j %T %M %R' | grep " $e" || true
            "${P[@]}" status -e "$e" | awk -F '\t' 'NF>=5 {a[$1]++;next} {print} END {for(k in a)print k,a[k]}';;
        rank|rank-reported|rank-archived)
            if [[ $action != rank-archived ]]; then "${P[@]}" rank -e "$e" --no-report --allow-incomplete; fi
            if [[ $action != rank-reported ]]; then "${P[@]}" rank -e "$e" --inputs archived --no-report --allow-incomplete; fi;;
        *) exit 2;;
    esac
done

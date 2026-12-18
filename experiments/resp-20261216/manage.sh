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
if [[ $# == 1 && ( $1 == rp16-direct || $1 == rp16-flu-rises || $1 == rp16-covid-feedback || $1 == rp16-covid-bridge ) ]]; then
    e=$1
    script=direct
    if [[ $e == rp16-flu-rises ]]; then script=flu_rise_transfer; fi
    if [[ $e == rp16-covid-feedback ]]; then script=covid_feedback; fi
    if [[ $e == rp16-covid-bridge ]]; then script=covid_bridge; fi
    case $action in
        plan|status|rank)
            if [[ $action == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$e" || true; fi
            .venv/bin/python "$D/$script.py" "$action";;
        launch)
            if squeue -ah -u "$USER" -o '%j' | grep -E "^$e(-rank)?$"; then exit 1; fi
            ids=$(.venv/bin/python "$D/$script.py" plan | tail -1)
            if [[ -z $ids ]]; then exit 0; fi
            opts=(--partition=general --time=02:00:00 --mem=12G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
            groups=(ready)
            if [[ $e == rp16-covid-feedback ]]; then groups+=(pulse forward); fi
            if [[ $e == rp16-covid-bridge ]]; then groups+=(forward); fi
            deps=afterok
            for group in "${groups[@]}"; do
                subset=$ids
                dep=()
                if (( ${#groups[@]} > 1 )); then
                    subset=$(.venv/bin/python "$D/$script.py" plan "$group" | tail -1)
                    if [[ -z $subset ]]; then continue; fi
                    if [[ $group == pulse && -n ${PULSE_ARCHIVE:-} ]]; then dep=(--dependency="afterok:$PULSE_ARCHIVE"); fi
                    if [[ $group == forward && -n ${FORWARD_ARCHIVE:-} ]]; then dep=(--dependency="afterok:$FORWARD_ARCHIVE"); fi
                fi
                job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$e" --array="$subset%16" \
                    --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/$script.py collect \$SLURM_ARRAY_TASK_ID")
                echo "$group $job"
                deps+=":${job%%;*}"
            done
            sbatch "${opts[@]}" --job-name="$e-rank" --dependency="$deps" \
                --output=output/slurm/%x-%j.log --wrap="bash $D/manage.sh rank $e";;
        *) exit 2;;
    esac
    exit
fi
if [[ $action == *-resume ]]; then
    [[ $# == 1 && $1 == rp16-joint ]]
    e=$1
    case $action in
        plan-resume|status-resume)
            squeue -ah -u "$USER" -o '%i %j %T %E' | grep " $e-" | grep -v RUNNING || true
            .venv/bin/python "$D/resume_archive.py" "$e";;
        launch-resume)
            # Never touch a replay while the original worker can still be writing.
            active=$(squeue -ah -u "$USER" -o '%F %j %T %E')
            grep -q "^${AFTER} $e-archive " <<< "$active"
            if grep -q " $e-archive-resume " <<< "$active"; then exit 1; fi
            grep -Fq "$RANK_JOB $e-archived-rank PENDING afterok:${AFTER}_*" <<< "$active"
            grep -Fq "$PAIRED_JOB $e-paired PENDING afterok:${AFTER}_*" <<< "$active"
            .venv/bin/python "$D/resume_archive.py" "$e"
            job=$(CHROMANTIS_TORCH_THREADS=1 sbatch --parsable --partition=general --mem=10G \
                --time=06:00:00 --deadline=2026-12-19T12:00:00 --dependency="afterany:$AFTER" \
                --array=0-15 --job-name="$e-archive-resume" --output=output/slurm/%x-%A_%a.log \
                --wrap=".venv/bin/python $D/resume_archive.py $e \$SLURM_ARRAY_TASK_ID \$SLURM_ARRAY_TASK_COUNT")
            echo "Resume array ${job%%;*}"
            for id in "$RANK_JOB" "$PAIRED_JOB"; do
                scontrol update JobId="$id" Dependency="afterok:${job%%;*}"
            done;;
        *) exit 2;;
    esac
    exit
fi
if [[ $action == launch ]]; then
    active=$(squeue -a -h -u "$USER" -o '%j')
    for e in "$@"; do
        if grep -Eq "^$e(-archive|-archive-resume|-reported-rank|-archived-rank|-fall|-fall-rank)?$" <<< "$active"; then
            echo "$e already has active jobs. Check status before resubmitting." >&2
            exit 1
        fi
    done
fi
for e in "$@"; do
    workers=6; gpu=(--partition=jlessler --qos=normal --cpus-per-task=12 --mem=110G)
    case "$e" in
        rp16-flu-refit|rp16-flu-holiday-refit|rp16-rsv-refit|rp16-covid-refit)
            disease=${e#rp16-}; disease=${disease%%-*}
            problem=us-$disease-production-coverage; lanes=3; hours=5
            if [[ ${REFIT_LAB:-0} != 1 ]]; then
                workers=4
                gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=6 --mem=48G)
            fi
            test -s "data/experiments/rp16-fall-inputs/$disease-archived-tasks.npz"
            if [[ $disease != flu ]]; then test -s "data/experiments/rp16-fall-inputs/$disease-thursday-tasks.npz"; fi;;
        rp16-flu) problem=us-flu-short-term-coverage; lanes=4; hours=8;;
        rp16-flu-pulse|rp16-flu-release|rp16-flu-winter-forward|rp16-flu-winter-confirm) problem=us-flu-short-term-coverage; lanes=3; hours=8;;
        rp16-flu-forward|rp16-flu-changes|rp16-flu-sources|rp16-flu-waves|rp16-flu-wave-confirm|rp16-flu-confirm|rp16-flu-delays|rp16-flu-gap-confirm|rp16-flu-persistence|rp16-flu-synchrony)
            problem=us-flu-short-term-coverage; lanes=3; hours=8; workers=4
            gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=6 --mem=48G);;
        rp16-joint) problem=us-respiratory-joint-short-term-coverage; lanes=3; hours=44;;
        rp16-cross) problem=us-respiratory-joint-short-term-coverage; lanes=3; hours=14;;
        rp16-covid-forward|rp16-covid-balance) problem=us-covid-12week-coverage; lanes=3; hours=10; workers=4
            gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=6 --mem=48G);;
        rp16-covid-extended|rp16-covid-long-changes) problem=us-covid-12week-coverage; lanes=3; hours=16;;
        rp16-covid-movement|rp16-covid-amplitude) problem=us-covid-short-term-coverage; lanes=3; hours=12;;
        rp16-covid-pulse) problem=us-covid-short-term-coverage; lanes=3; hours=7;;
        rp16-rsv-context) problem=us-rsv-short-term-coverage; lanes=3; hours=14;;
        rp16-rsv-delays|rp16-rsv-levels|rp16-rsv-pulse|rp16-covid-anchor)
            disease=${e#rp16-}
            problem=us-${disease%%-*}-short-term-coverage; lanes=3; hours=12; workers=4
            if [[ $e == rp16-rsv-levels ]]; then hours=9; fi
            gpu=(--partition=l40-gpu --qos=gpu_access --cpus-per-task=6 --mem=48G);;
        rp16-covid-paths|rp16-covid-outages|rp16-covid-turns|rp16-rsv-paths)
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
                extra=()
                if [[ $e == rp16-flu-forward ]]; then
                    .venv/bin/python "$D/flu_forward.py" prepare
                    extra=(--dataset data/processed/flu-forward-20261216.npz)
                elif [[ $e == rp16-flu-winter-forward ]]; then
                    panel=data/processed/flu-forward-20261216.npz
                    .venv/bin/python -c "import json
from chromantis.experiment.provenance import sha256
assert sha256('$panel')==json.load(open('data/experiments/rp16-flu-forward/experiment.json'))['dataset_sha256']"
                    extra=(--dataset "$panel")
                fi
                "${P[@]}" plan -e "$e" --problem "problems/$problem.json" --study "$D/$e.json" --device cuda "${extra[@]}"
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
            if [[ $e == *-refit ]]; then
                # The panel extends into November, but fitting stops at the end of 2025–26.
                # Score only the frozen label-free snapshots against the December 16 outcomes.
                opts=(--partition=general --kill-on-invalid-dep=yes --deadline="$deadline")
                replay=$(sbatch --parsable "${opts[@]}" --time=01:00:00 --mem=10G --dependency="afterok:$previous" --job-name="$e-fall" \
                    --array="0-$((count-1))%32" --output=output/slurm/%x-%A_%a.log \
                    --wrap="PYTHONPATH=data/experiments/$e/code/src .venv/bin/python $D/refit.py collect $e \$SLURM_ARRAY_TASK_ID")
                echo "$e replay ${replay%%;*}"
                sbatch "${opts[@]}" --time=03:00:00 --mem=16G --dependency="afterok:${replay%%;*}" --job-name="$e-fall-rank" \
                    --output=output/slurm/%x-%j.log --wrap="bash $D/manage.sh rank $e"
                continue
            fi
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
            "${P[@]}" status -e "$e" | awk -F '\t' 'NF>=5 {a[$1]++;next} {print} END {for(k in a)print k,a[k]}'
            if [[ $e == *-refit ]]; then .venv/bin/python "$D/refit.py" status "$e"; fi;;
        rank|rank-reported|rank-archived)
            if [[ $e == *-refit ]]; then
                .venv/bin/python "$D/refit.py" rank "$e"
                if [[ $e == rp16-flu-holiday-refit ]]; then .venv/bin/python "$D/freeze.py" rank; fi
                continue
            fi
            if [[ $action != rank-archived ]]; then "${P[@]}" rank -e "$e" --no-report --allow-incomplete; fi
            if [[ $action != rank-reported ]]; then "${P[@]}" rank -e "$e" --inputs archived --no-report --allow-incomplete; fi;;
        *) exit 2;;
    esac
done

#!/bin/bash
# Run from the Longleaf tapestry checkout. One study per disease and question.
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261218
P=(.venv/bin/python -m chromantis.experiment.planner)
deadline=$(TZ=America/New_York date -d '2026-12-20 05:37:00' +%s)
action=${1:?plan, launch, status or rank}
shift
if [[ $action == project || $action == projections ]]; then
    if (( ! $# )); then set -- rp16-flu-pulse rp16-rsv-pulse rp16-covid-pulse; fi
    for e in "$@"; do
        case $e in
            rp16-flu-pulse|rp16-rsv-pulse|rp16-covid-pulse) last=3;;
            rp18-*) last=31;;
            *) exit 2;;
        esac
        if [[ $action == projections ]]; then
            echo "$e completed projection comparisons of $((last+1))"
            find "data/experiments/rp18-projections/$e" -name paths.csv.gz | wc -l
            continue
        fi
        (( $(date +%s) < deadline )) || exit 1
        deps=()
        if [[ -n ${AFTER:-} ]]; then deps=(--dependency="afterany:$AFTER"); fi
        sbatch "${deps[@]}" --partition=general --array="0-$last%12" --job-name="rp18-map-$e" \
            --time=01:30:00 --mem=10G --output=output/slurm/%x-%A_%a.log \
            --wrap="bash $D/manage.sh map $e"
    done
    exit
fi
if [[ $action == map ]]; then
    remaining=$((deadline - $(date +%s)))
    (( remaining > 0 )) || exit 0
    exec timeout -k 30 "$remaining" .venv/bin/python "$D/paths.py" "$1" "$SLURM_ARRAY_TASK_ID"
fi
if (( ! $# )); then mapfile -t studies < <(.venv/bin/python "$D/design.py"); set -- "${studies[@]}"; fi
previous=${AFTER:-}
if [[ $action == launch || $action == status ]]; then
    active=$(squeue -a -h -u "$USER" -o '%i %j %T %M %R')
    if [[ $action == status ]]; then grep ' rp18-' <<< "$active" || true; fi
fi
if [[ $action == launch ]]; then
    for e in "$@"; do
        test -s "data/experiments/$e/jobs.csv"
        if awk -v e="$e" '$2==e || $2==e"-rank" {busy=1} END {exit !busy}' <<< "$active"; then
            echo "$e already in queue" >&2
            exit 1
        fi
    done
fi
for e in "$@"; do
    [[ $e =~ ^rp18-(flu|rsv|covid)-[a-z]+$ ]] || exit 2
    disease=${BASH_REMATCH[1]}
    case "$action" in
        plan)
            mkdir -p output/resp-20261218 output/slurm
            study=output/resp-20261218/$e.json
            .venv/bin/python "$D/design.py" "$e" > "$study"
            if [[ -s data/experiments/$e/jobs.csv ]]; then
                cmp "$study" "data/experiments/$e/study.json"
                echo "$e already planned"
            else
                "${P[@]}" plan -e "$e" --problem "problems/us-$disease-short-term-coverage.json" --study "$study" --device cuda
            fi;;
        launch)
            (( $(date +%s) < deadline )) || exit 1
            deps=()
            # Move each freed GPU on immediately. Also unblock if a previous worker failed.
            if [[ -n $previous ]]; then deps=(--dependency="aftercorr:$previous?afterany:$previous"); fi
            fit=$(sbatch --parsable "${deps[@]}" --job-name="$e" --array=0-5 --partition=jlessler \
                --qos=normal --gres=gpu:1 --nodes=1 --cpus-per-task=12 --mem=110G --time=08:00:00 \
                --output=output/slurm/%x-%A_%a.log --wrap="bash $D/manage.sh worker $e")
            previous=${fit%%;*}
            echo "$e train $previous"
            rank=$(sbatch --parsable --dependency="afterany:$previous" --partition=general --mem=48G \
                --job-name="$e-rank" --time=03:00:00 --output=output/slurm/%x-%j.log \
                --wrap="bash $D/manage.sh finish $e")
            echo "$e score $rank"
            AFTER=$previous bash "$D/manage.sh" project "$e";;
        worker|finish)
            remaining=$((deadline - $(date +%s)))
            (( remaining > 0 )) || exit 0
            if [[ $action == worker ]]; then
                # The final study may reach the deadline before all seeds fit.
                # Complete three matched seeds across all recipes first.
                if [[ $e == rp18-covid-reports ]]; then
                    LANES=3 GPUS=6 NTFY=0 timeout -k 30 "$remaining" bash scripts/jlessler.sbatch "$e" --retry-failed --seeds 760 761 762
                    remaining=$((deadline - $(date +%s)))
                    (( remaining > 0 )) || exit 0
                fi
                LANES=3 GPUS=6 NTFY=0 timeout -k 30 "$remaining" bash scripts/jlessler.sbatch "$e" --retry-failed
            else
                timeout -k 30 "$remaining" bash "$D/manage.sh" rank "$e"
            fi;;
        status)
            echo "$e"
            "${P[@]}" status -e "$e" | awk -F '\t' 'NF>=5 {a[$1]++;next} END {for(k in a)print k,a[k]}';;
        rank)
            # Use the same seed set as paths.py while later fits continue.
            seeds=()
            if [[ $e == rp18-covid-reports ]]; then seeds=(--seeds 760 761 762); fi
            "${P[@]}" rank -e "$e" --no-report --allow-incomplete "${seeds[@]}";;
        *) exit 2;;
    esac
done

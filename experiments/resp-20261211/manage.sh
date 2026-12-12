#!/bin/bash
# Run from tapestry. Array workers take new seeds from the shared dispatch queue.
set -euo pipefail
here=experiments/resp-20261211
planner=(.venv/bin/python -m chromantis.experiment.planner)
action=${1:?plan, launch, status or rank}
shift
(( $# )) || exit 2
if [[ $action == launch ]]; then
    opts=()
    # AFTER waits for a whole job. FOLLOW_ARRAY lets each GPU worker move on
    # as its corresponding predecessor finishes, including a timeout or failure.
    if [[ -n ${FOLLOW_ARRAY:-} ]]; then
        [[ -z ${AFTER:-} && $FOLLOW_ARRAY =~ ^[0-9]+$ ]] || exit 2
        AFTER=$FOLLOW_ARRAY
    fi
    if [[ -n ${AFTER:-} ]]; then opts+=(--dependency="afterany:$AFTER"); fi
    for e in "$@"; do test -s "data/experiments/$e/jobs.csv"; done
    job=$(LANES=${LANES:-4} sbatch --parsable "${opts[@]}" --time="${LIMIT:-05:00:00}" --job-name="$1" --array=0-5 scripts/flu_search.sbatch "$@")
    echo "$job"
    if [[ -n ${FOLLOW_ARRAY:-} ]]; then
        for i in {0..5}; do
            scontrol update JobId="${job%%;*}_$i" Dependency="afterany:${FOLLOW_ARRAY}_$i" >&2 ||
                echo "Check worker $i of submitted job $job before retrying any submission" >&2
        done
    fi
    exit
fi
for e in "$@"; do
    case "$action" in
        plan)
            case "$e" in
                rp11-*-early) p=us-flu-2022-23-prescribed-coverage;;
                rp11-*-late) p=us-flu-2023-24-prescribed-coverage;;
                rp11-joint*) p=us-respiratory-joint-short-term-coverage;;
                rp11-path*) p=us-flu-12week-coverage;;
                rp11-*) p=us-flu-short-term-coverage;;
                *) exit 2;;
            esac
            if [[ -e data/experiments/$e/jobs.csv ]]; then echo "Already planned $e, keeping its snapshot"; continue; fi
            "${planner[@]}" plan -e "$e" --problem "problems/$p.json" --study "$here/$e.json" --device cuda;;
        status) echo "$e"; "${planner[@]}" status -e "$e";;
        rank) "${planner[@]}" rank -e "$e" --no-report;;
        *) exit 2;;
    esac
done

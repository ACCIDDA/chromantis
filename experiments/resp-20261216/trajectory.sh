#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
e=${2:-rp16-flu}
name=$e-trajectories
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/trajectory.py" "$1" "$e";;
    launch|continue)
        if [[ $1 == continue ]]; then
            prior=${AFTER:?original trajectory array}
            [[ $(squeue -ah -j "$prior" -o '%j' | sort -u) == "$name" ]]
            if squeue -ah -u "$USER" -o '%j' | grep -x "$name-resume"; then exit 1; fi
            name="$name-resume"
        elif squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank|-resume|-resume-rank)?$"; then
            exit 1
        fi
        cases=$(.venv/bin/python "$D/trajectory.py" plan "$e" | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        memory=6G
        hours=1
        if [[ $e == rp16-covid-anchor ]]; then hours=2; memory=12G; fi
        if [[ $e == rp16-covid-paths ]]; then hours=4; fi
        opts=(--partition=general --time="$hours:00:00" --mem="$memory" --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        dep=()
        if [[ -n ${AFTER:-} ]]; then dep=(--dependency="afterok:$AFTER"); fi
        if [[ $1 == continue ]]; then dep=(--dependency="afterany:$prior"); fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name" --array="$cases%12" \
              --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/trajectory.py collect $e \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
           --output=output/slurm/%x-%j.log --wrap="bash $D/trajectory.sh rank $e";;
    *) exit 2;;
esac

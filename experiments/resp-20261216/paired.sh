#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
e=${2:?study name}
name=$e-paired
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/paired.py" "$e" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank)?$"; then exit 1; fi
        n=$(.venv/bin/python -c "import json; print(len(json.load(open('data/experiments/$e/study.json'))['candidates']))")
        opts=(--partition=general --time=01:00:00 --mem=10G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        dep=()
        if [[ -n ${AFTER:-} ]]; then dep=(--dependency="afterok:$AFTER"); fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name" --array="${CASES:-0-$((n-1))%12}" \
              --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/paired.py $e collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
           --output=output/slurm/%x-%j.log --wrap="bash $D/paired.sh rank $e";;
    *) exit 2;;
esac

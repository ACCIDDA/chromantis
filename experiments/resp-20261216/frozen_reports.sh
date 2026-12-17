#!/bin/bash
set -euo pipefail
export PYTHONPATH=data/experiments/rp16-covid-outages/code/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
name=rp16-covid-frozen
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/frozen_reports.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank)?$"; then exit 1; fi
        cases=$(.venv/bin/python "$D/frozen_reports.py" plan | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        opts=(--partition=general --time=03:00:00 --mem=12G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        job=$(sbatch --parsable "${opts[@]}" --job-name="$name" --array="$cases" \
            --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/frozen_reports.py collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
           --output=output/slurm/%x-%j.log --wrap="bash $D/frozen_reports.sh rank";;
    *) exit 2;;
esac

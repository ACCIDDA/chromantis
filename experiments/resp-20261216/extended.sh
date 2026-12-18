#!/bin/bash
set -euo pipefail
export PYTHONPATH=data/experiments/rp16-covid-extended/code/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
name=rp16-covid-interruptions
if [[ ${LONG_BALANCE:-0} == 1 ]]; then
    export PYTHONPATH=data/experiments/rp16-covid-balance/code/src
    name=rp16-covid-balance-interruptions
elif [[ ${LONG_FORWARD:-0} == 1 ]]; then
    export PYTHONPATH=data/experiments/rp16-covid-forward/code/src
    name=rp16-covid-forward-interruptions
elif [[ ${LONG_CHANGES:-0} == 1 ]]; then
    export PYTHONPATH=data/experiments/rp16-covid-long-changes/code/src
    name=rp16-covid-long-changes-interruptions
fi
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/extended.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank)?$"; then exit 1; fi
        cases=$(.venv/bin/python "$D/extended.py" plan | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        opts=(--partition=general --time=03:00:00 --mem=12G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        dep=()
        if [[ -n ${AFTER:-} ]]; then dep=(--dependency="afterok:$AFTER"); fi
        job=$(sbatch --parsable "${opts[@]}" --job-name="$name" "${dep[@]}" --array="$cases%12" \
            --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/extended.py collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
           --output=output/slurm/%x-%j.log --wrap="bash $D/extended.sh rank";;
    *) exit 2;;
esac

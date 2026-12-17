#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
case "${2:-seasons}" in
    seasons) study=seasons; name=rp16-baselines;;
    paths) study=paths; name=rp16-paths;;
    weekly) study=weekly; name=rp16-weekly;;
    strict_fall) study=strict_fall; name=rp16-strict-fall; export THURSDAY=0;;
    thursday) study=strict_fall; name=rp16-thursday-fall; export THURSDAY=1; test -s data/experiments/rp16-fall-inputs/nov12.npz;;
    bias) study=bias; name=rp16-bias;;
    coupling) study=coupling; name=rp16-coupling;;
    *) exit 2;;
esac
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/$study.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank)?$"; then exit 1; fi
        if [[ $study == coupling || $study == bias || $study == strict_fall ]]; then
            CASES=$(.venv/bin/python "$D/$study.py" plan | tail -1)
            if [[ -z $CASES ]]; then exit 0; fi
        fi
        opts=(--partition=general --time=00:45:00 --mem=10G --deadline=2026-12-19T12:00:00)
        dep=()
        if [[ -n ${AFTER:-} ]]; then dep=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes); fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name=$name --array="${CASES:-0-5}" \
              --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/$study.py collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name=$name-rank --dependency="afterok:${job%%;*}" \
           --kill-on-invalid-dep=yes --output=output/slurm/%x-%j.log --wrap="bash $D/seasons.sh rank ${2:-seasons}";;
    *) exit 2;;
esac

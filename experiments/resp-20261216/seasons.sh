#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep rp16-baselines || true; fi
        .venv/bin/python "$D/seasons.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E '^rp16-baselines(-rank)?$'; then exit 1; fi
        opts=(--partition=general --time=00:45:00 --mem=10G --deadline=2026-12-19T12:00:00)
        job=$(sbatch --parsable "${opts[@]}" --job-name=rp16-baselines --array="${CASES:-0-5}" \
              --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/seasons.py collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name=rp16-baselines-rank --dependency="afterok:${job%%;*}" \
           --kill-on-invalid-dep=yes --output=output/slurm/%x-%j.log --wrap="bash $D/seasons.sh rank";;
    *) exit 2;;
esac

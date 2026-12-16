#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1
D=experiments/resp-20261216
P=(.venv/bin/python "$D/strict.py")
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep rp16-strict || true; fi
        "${P[@]}" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E '^rp16-strict(-combine|-rank)?$'; then exit 1; fi
        cases=$("${P[@]}" plan | tail -1)
        opts=(--partition=general --time=02:00:00 --mem=12G --deadline=2026-12-19T12:00:00
              --kill-on-invalid-dep=yes --output=output/slurm/%x-%A_%a.log)
        dep=()
        if [[ -n $cases ]]; then
            job=$(sbatch --parsable "${opts[@]}" --job-name=rp16-strict --array="$cases%32" \
                --wrap=".venv/bin/python $D/strict.py member \$SLURM_ARRAY_TASK_ID")
            echo "Replay $job"
            dep=(--dependency="afterok:${job%%;*}")
        fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name=rp16-strict-combine --array=0-5 \
            --wrap=".venv/bin/python $D/strict.py combine \$SLURM_ARRAY_TASK_ID")
        echo "Combine $job"
        sbatch "${opts[@]}" --job-name=rp16-strict-rank --dependency="afterok:${job%%;*}" \
            --wrap="bash $D/strict.sh rank";;
    *) exit 2;;
esac

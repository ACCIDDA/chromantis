#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1
D=experiments/resp-20261216
name=rp16-strict
script=strict
if [[ ${RSV:-0} == 1 ]]; then
    name=rp16-rsv-reference
    script=rsv_reference
    [[ $1 != continue ]]
fi
P=(.venv/bin/python "$D/$script.py")
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        "${P[@]}" "$1";;
    continue)
        # The three-Hub GRUs need more than two hours on the older CPU nodes.
        # Preserve the original array and its downstream jobs. Only finish missing views.
        prior=${AFTER:?original replay array}
        join=${COMBINE:?waiting combine array}
        [[ $(squeue -ah -j "$join" -o '%j %T' | sort -u) == 'rp16-strict-combine PENDING' ]]
        if squeue -ah -u "$USER" -o '%j' | grep -x rp16-strict-resume; then exit 1; fi
        cases=$("${P[@]}" status | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        job=$(sbatch --parsable --partition=general --time=05:00:00 --mem=12G \
            --deadline=2026-12-19T12:00:00 --job-name=rp16-strict-resume --array="$cases%32" \
            --dependency="afterany:$prior" --output=output/slurm/%x-%A_%a.log \
            --wrap=".venv/bin/python $D/$script.py member \$SLURM_ARRAY_TASK_ID")
        echo "Continue $job"
        scontrol update JobId="$join" Dependency="afterok:${job%%;*}";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-combine|-rank)?$"; then exit 1; fi
        cases=$("${P[@]}" plan | tail -1)
        opts=(--partition=general --time=02:00:00 --mem=12G --deadline=2026-12-19T12:00:00
              --kill-on-invalid-dep=yes --output=output/slurm/%x-%A_%a.log)
        dep=()
        if [[ -n $cases ]]; then
            job=$(sbatch --parsable "${opts[@]}" --job-name="$name" --array="$cases%32" \
                --wrap=".venv/bin/python $D/$script.py member \$SLURM_ARRAY_TASK_ID")
            echo "Replay $job"
            dep=(--dependency="afterok:${job%%;*}")
        fi
        if [[ $script == rsv_reference ]]; then
            sbatch "${opts[@]}" "${dep[@]}" --job-name="$name-rank" --wrap="RSV=1 bash $D/strict.sh rank"
            exit 0
        fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name=rp16-strict-combine --array=0-5 \
            --wrap=".venv/bin/python $D/strict.py combine \$SLURM_ARRAY_TASK_ID")
        echo "Combine $job"
        sbatch "${opts[@]}" --job-name=rp16-strict-rank --dependency="afterok:${job%%;*}" \
            --wrap="bash $D/strict.sh rank";;
    *) exit 2;;
esac

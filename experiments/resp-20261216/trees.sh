#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
name=rp16-trees
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%j %T' | grep "$name" | sort | uniq -c || true; fi
        .venv/bin/python "$D/trees.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-prepare|-rank)?$"; then exit 1; fi
        cases=$(.venv/bin/python "$D/trees.py" plan | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        opts=(--partition=general --time=03:00:00 --mem=6G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        parts=()
        for i in 0 1; do
            year=$((2024+i))
            if [[ ! -s data/experiments/$name/$year-$((year+1))-test.npz ]]; then parts+=("$i"); fi
        done
        dep=()
        if (( ${#parts[@]} )); then
            prep=$(sbatch --parsable "${opts[@]}" --job-name="$name-prepare" --array="$(IFS=,; echo "${parts[*]}")" \
                --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/trees.py prepare \$SLURM_ARRAY_TASK_ID")
            echo "Prepare $prep"
            dep=(--dependency="afterok:${prep%%;*}")
        fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name" --array="$cases%24" \
            --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/trees.py fit \$SLURM_ARRAY_TASK_ID")
        echo "Fit $job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
           --output=output/slurm/%x-%j.log --wrap="bash $D/trees.sh rank";;
    *) exit 2;;
esac

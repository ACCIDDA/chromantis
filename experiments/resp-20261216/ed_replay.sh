#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHROMANTIS_TORCH_THREADS=1
D=experiments/resp-20261216
name=rp16-ed-replay
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%j %T' | grep "$name" | sort | uniq -c || true; fi
        .venv/bin/python "$D/ed_replay.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-ensemble|-rank)?$"; then exit 1; fi
        cases=$(.venv/bin/python "$D/ed_replay.py" plan | tail -1)
        opts=(--partition=general --time=03:00:00 --mem=10G --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        dep=()
        if [[ -n $cases ]]; then
            job=$(sbatch --parsable "${opts[@]}" --job-name="$name" --array="$cases%24" \
                --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/ed_replay.py collect \$SLURM_ARRAY_TASK_ID")
            echo "Replay $job"
            dep=(--dependency="afterok:${job%%;*}")
        fi
        todo=$(.venv/bin/python "$D/ed_replay.py" remaining | tail -1)
        if [[ -n $todo ]]; then
            job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name-ensemble" --array="$todo%12" \
                --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/ed_replay.py ensemble \$SLURM_ARRAY_TASK_ID")
            echo "Ensemble $job"
            dep=(--dependency="afterok:${job%%;*}")
        fi
        sbatch "${opts[@]}" "${dep[@]}" --job-name="$name-rank" --output=output/slurm/%x-%j.log \
            --wrap="bash $D/ed_replay.sh rank";;
    *) exit 2;;
esac

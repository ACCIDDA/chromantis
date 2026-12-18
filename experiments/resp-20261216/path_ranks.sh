#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
name=rp16-path-ranks
resources=(--time=01:00:00 --mem=6G)
script=path_ranks
export BLEND=${BLEND:-0}
if [[ $BLEND == 1 ]]; then name=rp16-blend; script=blend_paths; fi
export CONFIRM=${CONFIRM:-0}
if [[ $CONFIRM == 1 ]]; then name+=-confirm; fi
export PERSISTENCE=${PERSISTENCE:-0}
if [[ $PERSISTENCE == 1 ]]; then
    [[ $BLEND == 1 && $CONFIRM == 0 ]]
    name=rp16-blend-persistence
fi
if [[ -n ${RISES:-} ]]; then
    [[ $BLEND == 0 && $CONFIRM == 0 && $PERSISTENCE == 0 ]]
    [[ $RISES == flu || $RISES == rsv || $RISES == covid ]]
    name=rp16-$RISES-rises
    script=rises
    if [[ -n ${FLU_GAPS:-} ]]; then
        [[ $RISES == flu && ${SPATIAL:-0} == 0 && ( $FLU_GAPS == delays || $FLU_GAPS == gap-confirm || $FLU_GAPS == synchrony || $FLU_GAPS == release ) ]]
        name=rp16-flu-$FLU_GAPS-rises
        if [[ $FLU_GAPS == synchrony ]]; then resources=(--time=03:00:00 --mem=12G); fi
        if [[ $FLU_GAPS == release ]]; then resources=(--time=02:00:00 --mem=10G); fi
    fi
    if [[ ${RSV_CONTEXT:-0} == 1 ]]; then
        [[ $RISES == rsv && ${SPATIAL:-0} == 0 ]]
        name=rp16-rsv-context-rises
    fi
    if [[ ${COVID_MOVEMENT:-0} == 1 ]]; then
        [[ $RISES == covid && ${SPATIAL:-0} == 0 ]]
        name=rp16-covid-movement-rises
        resources=(--time=03:00:00 --mem=16G)
    fi
    if [[ ${SPATIAL:-0} == 1 ]]; then
        name=rp16-$RISES-spatial
        script=spatial_paths
    fi
fi
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%i %j %T %M %R' | grep "$name" || true; fi
        .venv/bin/python "$D/$script.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-rank)?$"; then exit 1; fi
        cases=$(.venv/bin/python "$D/$script.py" plan | tail -1)
        if [[ -z $cases ]]; then exit 0; fi
        opts=(--partition=general "${resources[@]}" --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        dep=()
        if [[ -n ${AFTER:-} ]]; then dep=(--dependency="afterok:$AFTER"); fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name" --array="$cases%12" \
            --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/$script.py collect \$SLURM_ARRAY_TASK_ID")
        echo "$job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
            --output=output/slurm/%x-%j.log --wrap="bash $D/path_ranks.sh rank";;
    *) exit 2;;
esac

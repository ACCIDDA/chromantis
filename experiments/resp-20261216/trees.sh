#!/bin/bash
set -euo pipefail
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=experiments/resp-20261216
name=rp16-trees
script=trees
if [[ ${COVID_CARRY:-0} == 1 ]]; then
    name=rp16-covid-carry
    script=covid_carry
    for s in 2024-2025 2025-2026; do
        test -s data/experiments/rp16-covid-scale-confirm/$s/gaps-adjusted-smaller-3.npz
        test -s data/experiments/rp16-resp-trees-confirm/covid-$s/outages-3.npz
    done
elif [[ ${RSV_UPDATES:-0} == 1 ]]; then
    name=rp16-rsv-updates
    script=rsv_updates
    export CHROMANTIS_TORCH_THREADS=1
    for s in 2024-2025 2025-2026; do test -s data/experiments/rp16-rsv-frozen/$s-weekly.npz; done
elif [[ ${RSV_FREEZE:-0} == 1 ]]; then
    name=rp16-rsv-frozen
    script=rsv_frozen
    export CHROMANTIS_TORCH_THREADS=1
    test -s data/experiments/rp16-resp-trees-confirm/rsv-2025-2026/outages-3.npz
elif [[ ${SCALE_CONFIRM:-0} == 1 ]]; then
    name=rp16-covid-scale-confirm
    script=scale_confirm
    test -s output/resp-20261216/covid-scale-blend-sensitivity.csv
    for season in 2024-2025 2025-2026 2026-2027; do
        test -s "data/experiments/rp16-resp-trees-confirm/covid-$season/archived-weekly.npz"
    done
elif [[ ${COVID_SCALE:-0} == 1 ]]; then
    name=rp16-covid-scale
    script=covid_scale
    for season in 2024-2025 2025-2026; do
        test -s "data/experiments/rp16-resp-trees-confirm/covid-$season/archived-weekly.npz"
    done
elif [[ ${RESP:-0} == 1 || ${RESP_CONFIRM:-0} == 1 ]]; then
    name=rp16-resp-trees
    if [[ ${RESP_CONFIRM:-0} == 1 ]]; then name+=-confirm; fi
    script=resp_trees
    test -s output/resp-20261216/hub-weeks.csv
elif [[ ${PAIR_ED:-0} == 1 ]]; then
    name=rp16-ed-pairs
    script=ed_pairs
    test -s output/resp-20261216/flu-ed-mask.csv
elif [[ ${MASK_ED:-0} == 1 ]]; then
    name=rp16-ed-mask
    script=ed_mask
    export CHROMANTIS_TORCH_THREADS=1
    test -s output/resp-20261216/flu-ed-level.csv
elif [[ ${LEVEL:-0} == 1 ]]; then
    name=rp16-ed-level
    script=ed_trees
    test -s output/resp-20261216/flu-ed-trees.csv
elif [[ ${ED:-0} == 1 ]]; then
    [[ ${FALL:-0} == 0 && ${LAB:-0} == 0 && ${COMMUTE:-0} == 0 && ${DELAY:-0} == 0 ]]
    name=rp16-ed-trees
    script=ed_trees
    test -s data/experiments/rp16-fall-trees/test.npz
    test -s output/resp-20261216/flu-delay-trees.csv
elif [[ ${DELAY:-0} == 1 ]]; then
    [[ ${FALL:-0} == 0 && ${LAB:-0} == 0 && ${COMMUTE:-0} == 0 ]]
    name=rp16-delay-trees
    script=delay_trees
elif [[ ${COMMUTE:-0} == 1 ]]; then
    [[ ${FALL:-0} == 0 && ${LAB:-0} == 0 ]]
    name=rp16-commuting
    script=commuting
    for season in 2024-2025 2025-2026; do
        for bag in 0 1 2 3; do test -s "data/experiments/$name/$season-$bag.npz"; done
    done
elif [[ ${FALL:-0} == 1 ]]; then
    [[ ${LAB:-0} == 0 ]]
    name=rp16-fall-trees
    script=fall_trees
elif [[ ${LAB:-0} == 1 ]]; then
    name=rp16-clinical
    script=lab_trees
    for season in 2024-2025 2025-2026; do
        test -s "data/experiments/$name/$season-features.npz"
    done
fi
case "${1:?plan, launch, status or rank}" in
    plan|status|rank)
        if [[ $1 == status ]]; then squeue -ah -u "$USER" -o '%j %T' | grep "$name" | sort | uniq -c || true; fi
        .venv/bin/python "$D/$script.py" "$1";;
    launch)
        if squeue -ah -u "$USER" -o '%j' | grep -E "^$name(-prepare|-rank)?$"; then exit 1; fi
        if [[ $name == rp16-ed-level ]]; then
            if [[ -s output/resp-20261216/flu-ed-level-uncertainty.csv ]]; then exit 0; fi
            .venv/bin/python "$D/$script.py" plan
            sbatch --partition=general --time=01:00:00 --mem=8G --deadline=2026-12-19T12:00:00 \
                --job-name="$name-rank" --output=output/slurm/%x-%j.log --wrap="LEVEL=1 bash $D/trees.sh rank"
            exit
        fi
        cases=$(.venv/bin/python "$D/$script.py" plan | tail -1)
        if [[ -z $cases ]]; then
            if [[ $script == covid_carry && ! -s output/resp-20261216/covid-carry-comparisons.csv ]]; then
                sbatch --partition=general --time=03:00:00 --mem=16G --deadline=2026-12-19T12:00:00 \
                    --job-name="$name-rank" --output=output/slurm/%x-%j.log --wrap="COVID_CARRY=1 bash $D/trees.sh rank"
            fi
            exit 0
        fi
        mem=6G
        if [[ $script == scale_confirm || $script == covid_carry || $script == rsv_frozen || $script == rsv_updates ]]; then mem=16G; fi
        if [[ $script == ed_mask || $script == ed_pairs || $script == resp_trees || $script == covid_scale ]]; then mem=12G; fi
        opts=(--partition=general --time=03:00:00 --mem="$mem" --deadline=2026-12-19T12:00:00 --kill-on-invalid-dep=yes)
        parts=()
        if [[ $script == scale_confirm ]]; then
            for i in 0 1 2; do
                year=$((2024+i))
                if [[ ! -s data/experiments/$name/$year-$((year+1))/test.npz ]]; then parts+=("$i"); fi
            done
        fi
        if [[ $script == resp_trees ]]; then
            i=0
            for disease in rsv covid; do
                for season in 2024-2025 2025-2026; do
                    if [[ ! -s data/experiments/$name/$disease-$season/test.npz ]]; then parts+=("$i"); fi
                    i=$((i+1))
                done
            done
            if [[ ${RESP_CONFIRM:-0} == 1 ]]; then
                for disease in rsv covid; do
                    if [[ ! -s data/experiments/$name/$disease-2026-2027/test.npz ]]; then parts+=("$i"); fi
                    i=$((i+1))
                done
            fi
        fi
        if [[ $script == ed_pairs ]]; then
            for i in 0 1 2; do
                year=$((2024+i))
                if [[ ! -s data/experiments/$name/$year-$((year+1))-test.npz ]]; then parts+=("$i"); fi
            done
        fi
        if [[ $script == ed_mask && ! -s data/experiments/$name/test.npz ]]; then parts+=(0); fi
        for i in 0 1; do
            year=$((2024+i))
            if [[ $script == covid_scale && ! -s data/experiments/$name/$year-$((year+1))/test.npz ]]; then parts+=("$i"); fi
            if [[ $script == rsv_updates && ( ! -s data/experiments/$name/$year-$((year+1))-test.npz || ! -s data/experiments/$name/$year-$((year+1))-audit.csv ) ]]; then parts+=("$i"); fi
            if [[ ( $script == rsv_frozen || $script == covid_carry ) && ! -s data/experiments/$name/$year-$((year+1))-test.npz ]]; then parts+=("$i"); fi
            if [[ $script == trees && ! -s data/experiments/$name/$year-$((year+1))-test.npz ]]; then parts+=("$i"); fi
            if [[ $script == delay_trees && ! -s data/experiments/$name/$year-$((year+1))-delay-7.npz ]]; then parts+=("$i"); fi
        done
        if [[ $script == fall_trees && ! -s data/experiments/$name/test.npz ]]; then parts+=(0); fi
        if [[ $script == ed_trees && ! -s data/experiments/$name/train-9.npz ]]; then parts+=(0); fi
        dep=()
        if (( ${#parts[@]} )); then
            prep=$(sbatch --parsable "${opts[@]}" --job-name="$name-prepare" --array="$(IFS=,; echo "${parts[*]}")" \
                --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/$script.py prepare \$SLURM_ARRAY_TASK_ID")
            echo "Prepare $prep"
            dep=(--dependency="afterok:${prep%%;*}")
        fi
        if [[ $script == rsv_updates && -n ${AFTER:-} ]]; then
            dep=(--dependency="afterok:$AFTER${prep:+:${prep%%;*}}")
        fi
        job=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --job-name="$name" --array="$cases%24" \
            --output=output/slurm/%x-%A_%a.log --wrap=".venv/bin/python $D/$script.py fit \$SLURM_ARRAY_TASK_ID")
        echo "Fit $job"
        sbatch "${opts[@]}" --job-name="$name-rank" --dependency="afterok:${job%%;*}" \
            --output=output/slurm/%x-%j.log --wrap="RESP=${RESP:-0} PAIR_ED=${PAIR_ED:-0} MASK_ED=${MASK_ED:-0} FALL=${FALL:-0} LAB=${LAB:-0} COMMUTE=${COMMUTE:-0} DELAY=${DELAY:-0} ED=${ED:-0} bash $D/trees.sh rank";;
    *) exit 2;;
esac

#!/bin/bash
#SBATCH --job-name=live16-panels
#SBATCH --partition=general
#SBATCH --cpus-per-task=10
#SBATCH --mem=110G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=data/operational-20261216
P=$R/processed
O=production/output/live-20261216
mkdir -p "$P" "$O"
grep -q '"dataset_key": "delphi_nwss_aux"' "$R/pull.log"
build=(.venv/bin/python -m chromantis.dataset.build)
"${build[@]}" nwss-indices --data-root "$R" > "$R/nwss-indices.log" 2>&1
for label in '' -coverage -rsv; do
    spec=()
    if [[ -n "$label" ]]; then spec=(--spec datasets/respiratory-us-weekly$label.json); fi
    "${build[@]}" build --data-root "$R" --workers 8 "${spec[@]}" --output "$P/panel$label.npz" > "$R/build$label.log" 2>&1
done
.venv/bin/python - <<'PY'
from chromantis.dataset.build import load, for_hub
import numpy as np
for hub, name, pathogen in [('flusight','panel-coverage','flu'),('covid','panel-coverage','covid'),('rsv','panel-rsv','rsv')]:
    p = for_hub(load('data/operational-20261216/processed/'+name+'.npz'), hub)
    assert str(p['issuance_dates'][-1])=='2026-12-16' and str(p['dates'][-1])=='2026-12-12'
    for signal in (f'nhsn_{pathogen}_admissions', f'nssp_{pathogen}_proportion'):
        v = p['asof_targets'][-1,-1,:,list(p['target_names']).index(signal)]
        print(signal,np.isfinite(v).sum(),len(v))
        assert np.isfinite(v).sum() >= 45
PY
sha256sum "$P"/panel*.npz
.venv/bin/python -m chromantis.production.season_peak --checkpoints data/production-fits/peak-production-20261014 --dataset "$P/panel.npz" --issuance 2026-12-16 --samples 6000 --out "$O/peak"

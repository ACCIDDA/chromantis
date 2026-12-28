#!/bin/bash
#SBATCH --job-name=resp-inputs
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=75G
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm/%x-%j.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
day=${1:?Wednesday issuance}
R=data/operational-${day//-/}
P=$R/processed/panel-coverage.npz
mkdir -p "$R/processed"
# Cap the calendar at the nominal Wednesday. The as-of arrays use the extended
# deadlines but all three models stop reading at the preceding Saturday.
.venv/bin/python -m chromantis.dataset.build build --data-root "$R" --workers 7 \
    --start 2025-08-02 --truth-day "$day" --spec datasets/respiratory-us-weekly-coverage.json \
    --sources nhsn_flu_admissions nhsn_covid_admissions nhsn_rsv_admissions \
    nssp_flu_proportion nssp_covid_proportion nssp_rsv_proportion kinsa_ili --output "$P"
.venv/bin/python - "$P" "$day" <<'PY'
import sys
import numpy as np
from chromantis.dataset.build import load, for_hub, context_end
panel = load(sys.argv[1])
for hub, name in [('flusight','flu'),('covid','covid'),('rsv','rsv')]:
    p = for_hub(panel, hub)
    assert str(p['issuance_dates'][-1]) == sys.argv[2] and str(p['dates'][-1]) == context_end(sys.argv[2])
    for signal in (f'nhsn_{name}_admissions', f'nssp_{name}_proportion'):
        v = p['asof_targets'][-1,-1,:,list(p['target_names']).index(signal)]
        print(signal, p['dates'][-1], p['forecast_cutoff_utc'][-1], np.isfinite(v).sum(), 'US', v[list(p['locations']).index('US')])
        assert np.isfinite(v).sum() >= 45
assert np.isfinite(panel['asof_covariates_national'][-1,-10:]).any()
PY

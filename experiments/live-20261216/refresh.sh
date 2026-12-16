#!/bin/bash
# Longleaf login node. The location tables are fixed; each pulled source gets a new dated snapshot.
set -euo pipefail
export PYTHONPATH=src
R=data/operational-20261216
for hub in FluSight covid19 rsv; do git -C production/hubs/$hub-forecast-hub pull --ff-only --quiet; done
.venv/bin/python - <<'PY'
from chromantis.production.hubs import HUBS, truth
from pathlib import Path
for hub, spec in HUBS.items():
    for target in spec['targets']:
        d = truth(lambda f: (Path(spec['clone'])/f).read_bytes(), target).dropna()
        weeks = d[d.date=='2026-12-12']
        print(target, d.date.max(), len(weeks))
        assert len(weeks) >= 45, 'Wait for the new weekly release'
PY
if [[ "${1:-}" == --check ]]; then exit; fi
mkdir "$R"
cp -r data/operational-20261209/{catalog.json,metadata} "$R/"
ln -s "$PWD/data/raw" "$R/raw"
ln -s "$PWD/data/mirrors" "$R/mirrors"
.venv/bin/python -u -m chromantis.data --data-root "$R" pull delphi_nhsn delphi_nssp hub_flusight_current hub_rsv_current hub_covid_current pophive_kinsa_ili delphi_fluview_ilinet delphi_fluview_clinical delphi_nwss delphi_nwss_aux > "$R/pull.log" 2>&1
sbatch experiments/live-20261216/build.sbatch

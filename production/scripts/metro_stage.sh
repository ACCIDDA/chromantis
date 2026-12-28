#!/bin/bash
# Run on the laptop after the weekly update. Stage the same input snapshots in tapestry on Longleaf.
set -euo pipefail
M=production/hubs/flu-metrocast
F=production/hubs/FluSight-forecast-hub
day=${1:?Wednesday issuance}
O=production/output/live-${day//-/}/metro
S=$O/source
LL=/hickory/proj/jlessler/projects/tapestry-all/tapestry
for d in "$M" "$F"; do git -C "$d" pull --ff-only -q; done
mkdir -p "$S"
.venv/bin/python - "$O" "$day" <<'PY'
from pathlib import Path
import pandas as pd, sys
out = Path(sys.argv[1])
day = pd.Timestamp(sys.argv[2])
assert day.weekday()==2
last, previous = [(day-pd.Timedelta(days=n)).date().isoformat() for n in (4,11)]
m = pd.read_csv('production/hubs/flu-metrocast/target-data/latest-data.csv').dropna()
ed = m[m.target=='Flu ED visits pct'].groupby('location').target_end_date.max()
print(ed.value_counts())
assert (ed==last).sum() >= 90, 'Waiting for weekly ED update'
h = m[m.target=='Flu hosp admits'].groupby('location').target_end_date.max()
assert len(h)==7 and (h==previous).all(), h
d = pd.read_parquet('production/hubs/FluSight-forecast-hub/target-data/time-series.parquet')
x = d[(d.location=='06') & (d.target=='wk inc flu hosp') & (d.as_of==d.as_of.max())].set_index('target_end_date').observation
x.index = x.index.astype(str)
# Both weeks must come from one publication. The weekly file was posted before the revision archive.
latest = pd.read_csv('production/hubs/FluSight-forecast-hub/target-data/target-hospital-admissions.csv',dtype={'location':str})
ca = latest[latest.location=='06'].set_index('date').value
if x.index.max() < last:
    print('Using FluSight weekly NHSN file for both weeks')
    x = ca
else:
    for day in [previous,last]:
        assert x[day] == ca[day], 'Check California data revision'
assert x.index.max()==last and x[previous]>0
g = x[last]/x[previous]
print(x.tail(3),g)
assert 0<g<10
(out/'growth.txt').write_text(str(g)+'\n')
x.rename('value').rename_axis('date').to_csv(out/'nhsn-california.csv')
PY
gh api "repos/reichlab/flu-metrocast/commits/$(git -C "$M" rev-parse HEAD)" > "$S/commit.json"
cp "$M"/target-data/{latest-data,time-series}.csv "$M"/auxiliary-data/locations.csv "$M"/hub-config/tasks.json "$S/"
curl -fsSL --retry 3 -o "$S/ca-rv-dashboard.csv" https://data.chhs.ca.gov/dataset/6724b36f-b89e-4fa7-9cbb-290526894511/resource/00a147ba-0410-4699-9e34-fd18bbb7017d/download/rv-dashboard.csv
ssh -q longleaf.unc.edu "mkdir -p $LL/$O"
rsync -a --update "$O/" "chadi@longleaf.unc.edu:$LL/$O/"

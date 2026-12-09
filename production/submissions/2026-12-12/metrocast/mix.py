"""12 Dec MetroCast ED candidate C: equal mixture of the two saved models, at every location and week.

50 trajectories drawn (seed 0) from the spliced file (4-week r010_c08 for weeks 0-3, full_season_finalist_1 after)
and 50 from full_season_finalist_1 alone, both unchanged and trained on 2022-23..2025-26 with the calendar input,
cut at 12 June 2027 and renumbered S1-S100. The same sample IDs are drawn at every location, so trajectories stay
joint across locations within each half.
Usage: python mix.py OUT.parquet
"""
import sys
import numpy as np, pandas as pd
sp = pd.read_parquet('spliced/2026-12-12-ACCIDDA-Chromantis.parquet')
fs = pd.read_parquet('fullseason/2026-12-12-ACCIDDA-Chromantis-fullseason.parquet')
fs = fs[pd.to_datetime(fs.target_end_date) <= '2027-06-12']
for d in (sp, fs):
    d['target_end_date'] = pd.to_datetime(d.target_end_date).dt.date; d['reference_date'] = pd.to_datetime(d.reference_date).dt.date
rng = np.random.default_rng(0)
ids = [f'S{i}' for i in range(1, 101)]
a, b = sorted(rng.choice(ids, 50, replace=False), key=lambda s: int(s[1:])), sorted(rng.choice(ids, 50, replace=False), key=lambda s: int(s[1:]))
x = sp[sp.output_type_id.isin(a)].copy(); x['output_type_id'] = x.output_type_id.map({s: f'S{i + 1}' for i, s in enumerate(a)})
y = fs[fs.output_type_id.isin(b)][sp.columns].copy(); y['output_type_id'] = y.output_type_id.map({s: f'S{i + 51}' for i, s in enumerate(b)})
out = pd.concat([x, y]).sort_values(['location', 'output_type_id', 'target_end_date'])
assert out.groupby(['location', 'target_end_date']).output_type_id.nunique().eq(100).all() and len(out) == len(sp)
out.to_parquet(sys.argv[1], index=False)
print(len(out), 'rows')

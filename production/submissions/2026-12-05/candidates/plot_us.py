"""US admissions and the sum of the states: medians of the main candidates on the 2 Dec reports vs the other teams' median."""
import glob, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-02'
def med(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[(d.target == 'wk inc flu hosp') & (d.output_type == 'quantile')]
    d = d[d.horizon.between(0, 3) & (d.output_type_id.astype(float).round(3) == 0.5)]
    d['date'] = pd.to_datetime(d.target_end_date); return d.pivot_table(index='date', columns='location', values='value')
peer = [med(f) for f in glob.glob(f'{H}/model-output/*/2026-12-05-*') + glob.glob(f'{O}/pending/*/2026-12-05-*')
        if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble', 'FluSight-baseline')]
pm = pd.concat(peer, keys=range(len(peer))).groupby(level=1).median()
F = {f'Other teams, median of {len(peer)}': (pm, '0.35'),
     'B7 as in production (3 members)': (med(f'{O}/b7-cs050/2026-12-05-ACCIDDA-Chromantis.csv'), 'C2'),
     'B7 member B5 alone (ILI-pretrained)': (med(f'{O}/candidates/b7.B5_confirmed_candidate_1/2026-12-05-ACCIDDA-Chromantis.csv'), 'C1'),
     'Masked A (production model)': (med(f'{O}/masked-a-20261122/2026-12-05-ACCIDDA-Chromantis.csv'), 'C0'),
     'Masked A without 2022-23': (med(f'{O}/masked-a-no2223-20261202/2026-12-05-ACCIDDA-Chromantis.csv'), 'C9')}
o = pd.read_csv(f'{H}/target-data/target-hospital-admissions.csv', dtype={'location': str}); o['date'] = pd.to_datetime(o.date)
o = o[o.date >= '2026-09-15'].pivot_table(index='date', columns='location', values='value')
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (title, f) in zip(ax, [('US', lambda t: t['US']), ('Sum of the 50 states, DC and PR', lambda t: t.drop(columns='US').sum(1))]):
    a.plot(o.index, f(o), 'k.-', label='observed (Hub target data, 2 Dec)')
    for k, (t, c) in F.items(): a.plot(t.index, f(t), '-o', color=c, ms=3, label=k)
    a.set_title(f'{title}: weekly flu admissions, medians', fontsize=9); a.set_ylim(0, None); a.tick_params(labelsize=7)
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig('production/submissions/2026-12-05/candidates/us-candidates-20261205.png', dpi=130)

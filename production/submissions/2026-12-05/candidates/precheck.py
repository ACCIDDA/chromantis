"""Pre-submission checks of the 5 Dec file (masked A without calendar, half correction, + Peak8 peak targets)."""
import glob, numpy as np, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-02'
F = f'{O}/combined-masked-a-cal0-20261202-cs050/2026-12-05-ACCIDDA-Chromantis.csv'
new = pd.read_csv(F, dtype={'location': str, 'output_type_id': str})
last = pd.read_csv('production/submissions/2026-11-28/2026-11-28-ACCIDDA-Chromantis.csv', dtype={'location': str, 'output_type_id': str})
print('rows', len(new), 'last week', len(last), '| columns same:', list(new.columns) == list(last.columns))
print('targets', new.groupby('target').size().to_dict())
print('NaN values:', new.value.isna().sum(), '| reference dates', new.reference_date.unique())
key = ['target', 'horizon', 'location', 'output_type', 'output_type_id']
s1 = set(map(tuple, new[key].astype(str).values)); s0 = set(map(tuple, last[key].astype(str).values))
print('task keys only in new:', len(s1 - s0), '| only in last week:', len(s0 - s1))
print('horizon values:', sorted(new.horizon.dropna().unique().tolist()), new.horizon.dtype)
w = new[new.output_type == 'quantile'].copy(); w['q'] = w.output_type_id.astype(float)
mono = w.sort_values('q').groupby(['target', 'horizon', 'location']).value.apply(lambda v: (np.diff(v.values) >= -1e-12).all())
print('quantiles non-decreasing everywhere:', bool(mono.all()))
h = w[w.target == 'wk inc flu hosp']; e = w[w.target == 'wk inc flu prop ed visits']
print('admissions: negative', (h.value < 0).sum(), '| non-integer', (h.value % 1 != 0).sum(), '| ED share range', e.value.min(), e.value.max())
pk = new[new.target == 'peak week inc flu hosp']; print('peak-week probabilities sum per location: min %.4f max %.4f' % tuple(pk.groupby('location').value.sum().agg(['min', 'max'])))
# Position against the other teams: share of other models below our median, per task (top and bottom 10%)
ab = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('location').abbreviation
def load(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[d.target.isin(['wk inc flu hosp', 'wk inc flu prop ed visits']) & (d.output_type == 'quantile')]
    d = d[d.horizon.between(0, 3)]; d['q'] = d.output_type_id.astype(float).round(3); return d
peers = {f.split('/')[-2]: load(f) for f in glob.glob(f'{H}/model-output/*/2026-12-05-*') + glob.glob(f'{O}/pending/*/2026-12-05-*')
         if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble')}
print('other models:', len(peers))
k3 = ['target', 'horizon', 'location']
P = pd.concat([d.assign(model=m) for m, d in peers.items()])
ours = load(F)
for t in ['wk inc flu hosp', 'wk inc flu prop ed visits']:
    pm = P[(P.q == 0.5) & (P.target == t)].pivot_table(index=['horizon', 'location'], columns='model', values='value')
    om = ours[(ours.q == 0.5) & (ours.target == t)].set_index(['horizon', 'location']).value
    frac = pm.lt(om, axis=0).sum(1) / pm.notna().sum(1)
    hi = sorted({ab.get(l, l) for (_, l) in frac[frac > 0.9].index}); lo = sorted({ab.get(l, l) for (_, l) in frac[frac < 0.1].index})
    hh = frac[frac > 0.9].reset_index(); hh['loc'] = hh.location.map(lambda l: ab.get(l, l)); print('  high (horizon: locations):', hh.groupby('horizon')['loc'].apply(list).to_dict())
    print(f'{t}: above 90% of other models at some horizon: {len(hi)} {hi} | below 90%: {len(lo)} {lo}')
    # 50% and 90% interval width relative to the other models' median width
    def width(d, a, b):
        x = d[(d.target == t)].pivot_table(index=['horizon', 'location'], columns='q', values='value')
        return (x[b] - x[a]) if a in x and b in x else None
    ow = width(ours, 0.25, 0.75); pw = pd.concat({m: v for m, d in peers.items() if (v := width(d, 0.25, 0.75)) is not None}, axis=1).median(1)
    ow9 = width(ours, 0.05, 0.95); pw9 = pd.concat({m: v for m, d in peers.items() if (v := width(d, 0.05, 0.95)) is not None}, axis=1).median(1)
    r = (ow / pw).groupby(level=0).median(); r9 = (ow9 / pw9).groupby(level=0).median()
    print(f'  median width ratio ours / other models, 50% interval by horizon: {r.round(2).to_dict()} | 90%: {r9.round(2).to_dict()}')
# Peak targets vs weekly forecast
pkw = pk.copy(); pkw['wk'] = pkw.output_type_id
usw = pkw[pkw.location == 'US'].set_index('wk').value
print('Peak8 US peak-week probability: on or before 5 Dec %.2f, 12-26 Dec %.2f, later %.2f' % (usw[usw.index <= '2026-12-05'].sum(), usw[(usw.index > '2026-12-05') & (usw.index <= '2026-12-26')].sum(), usw[usw.index > '2026-12-26'].sum()))
ps = new[(new.target == 'peak inc flu hosp')]; ps = ps.assign(q=ps.output_type_id.astype(float))
wk = ours[(ours.target == 'wk inc flu hosp') & (ours.q == 0.5)].groupby('location').value.max()
pmed = ps[ps.q == 0.5].set_index('location').value
bad = (pmed.reindex(wk.index) < wk)
print('locations where the peak-size median < our largest weekly median (weeks 0-3):', int(bad.sum()), 'of', int(bad.notna().sum()), '| US peak median', pmed.get('US'), 'vs weekly max', wk.get('US'))

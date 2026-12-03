"""Masked A (5 Dec) against the evidence and the other Hub models: falls by week 3, and bottom-10% positions."""
import glob, sys, numpy as np, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-02'
ab = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('location').abbreviation
def load(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    return d[d.target.isin(['wk inc flu hosp', 'wk inc flu prop ed visits']) & (d.output_type == 'quantile') & d.horizon.between(0, 3)]
def med(d): return d[d.output_type_id.astype(float).round(3) == 0.5]
ours = med(load(sys.argv[1] if len(sys.argv) > 1 else f'{O}/combined-masked-a-20261122/2026-12-05-ACCIDDA-Chromantis.csv'))
b7 = med(load(f'{O}/b7-cs050/2026-12-05-ACCIDDA-Chromantis.csv'))
files = glob.glob(f'{H}/model-output/*/2026-12-05-*') + glob.glob(f'{O}/pending/*/2026-12-05-*')
peer = {f.split('/')[-2]: med(load(f)) for f in files if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble')}
print('other models:', len(peer) - 1, '+ FluSight-baseline')
P = pd.concat([d.assign(model=m) for m, d in peer.items()])
key = ['location', 'target', 'horizon']
pm = P[P.model != 'FluSight-baseline'].groupby(key).value.median().rename('peer')
x = P.merge(ours[key + ['value']].rename(columns={'value': 'ours'}), on=key)
pct = (x.value < x.ours).groupby([x.location, x.target, x.horizon]).mean().rename('pct_below_us')
def wide(d, t, name):
    w = d[d.target == t].pivot_table(index='location', columns='horizon', values='value'); return w[[0, 3]].set_axis([f'{name}0', f'{name}3'], axis=1)
ev = pd.read_csv('production/submissions/2026-12-05/amendment-not-submitted/evidence-20261202.csv').set_index('state')
ev['adm'] = ev.adm_raw * 1.05; ev.loc[ev.lab_pos < 0.6, 'lab_pos'] = np.nan
SIG = ['ed', 'adm', 'wastewater', 'ilinet', 'lab_pos']
ev['share_rising'] = (ev[SIG] > 1.05).sum(1) / ev[SIG].notna().sum(1)
for t, nm in [('wk inc flu hosp', 'ADMISSIONS'), ('wk inc flu prop ed visits', 'ED SHARE')]:
    T = wide(ours, t, 'ours').join(wide(b7, t, 'b7')).join(pm.xs(t, level=1).unstack()[[0, 3]].set_axis(['peer0', 'peer3'], axis=1))
    T['ours_wk3/wk0'] = T.ours3 / T.ours0; T['peer_wk3/wk0'] = T.peer3 / T.peer0; T['b7_wk3/wk0'] = T.b73 / T.b70
    T['min_pct'] = pct.xs(t, level=1).groupby(level=0).min()
    T.index = [ab.get(i, i) for i in T.index]
    T = T.join(ev[['share_rising']])
    print(f'\n== {nm}: ours falls by week 3 in', int((T.ours3 < T.ours0).sum()), 'locations; other models\' median falls in', int((T.peer3 < T.peer0).sum()),
          '; B7 in', int((T.b73 < T.b70).sum()), '; bottom 10% at some horizon:', int((T.min_pct < 0.10).sum()))
    pd.set_option('display.width', 250)
    sel = T[(T.ours3 < T.ours0) | (T.min_pct < 0.10) | T.index.isin(['US', 'CA', 'TX', 'NY', 'FL'])]
    print(sel.round(4 if t.endswith('visits') else 0).round({'ours_wk3/wk0': 2, 'peer_wk3/wk0': 2, 'b7_wk3/wk0': 2, 'min_pct': 2, 'share_rising': 2}).to_string())
    if t == 'wk inc flu hosp': print('sum of states wk3: ours', int(T.drop('US').ours3.sum()), '| other models median', int(T.drop('US').peer3.sum()))

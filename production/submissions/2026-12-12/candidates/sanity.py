"""Sanity of each FluSight candidate on the 9 Dec 2026 reports (reference date 12 Dec); same table as 2026-12-05/candidates/sanity.py.

Evidence share = share of a state's signals that rose >5% in the newest week (5 Dec over 28 Nov: ED share, admissions x 1.05,
wastewater, ILINet, lab positivity; production/output/2026-12-09/evidence-20261209.csv). Also the same share over two weeks
(5 Dec over 21 Nov, skipping Thanksgiving week). A fall (week-3 admissions median below week-0) is 'contradicted' where the
share is > 0.6, 'defended' where it is < 0.4. Other models: the 12 Dec Hub files merged in the local clone, full quantile sets."""
import glob, numpy as np, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-09'
ab = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('location').abbreviation
ev = pd.read_csv(f'{O}/evidence-20261209.csv').set_index('state')
ev['adm'] = ev.adm_raw * 1.05; ev['adm_2wk'] = ev.adm_raw_2wk * 1.05; ev.loc[ev.lab_pos < 0.6, 'lab_pos'] = np.nan
S = ['ed', 'adm', 'wastewater', 'ilinet', 'lab_pos']; S2 = [s + '_2wk' for s in S]
share = (ev[S] > 1.05).sum(1) / ev[S].notna().sum(1)
share2 = (ev[S2] > 1.10).sum(1) / ev[S2].notna().sum(1)   # two weeks: rising = > 1.05^2
def med(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[(d.target == 'wk inc flu hosp') & (d.output_type == 'quantile')]
    d = d[d.horizon.between(0, 3) & (d.output_type_id.astype(float).round(3) == 0.5)]
    t = d.pivot_table(index='location', columns='horizon', values='value'); t.index = [ab.get(i, i) for i in t.index]; return t
peers = {f.split('/')[-2]: med(f) for f in glob.glob(f'{H}/model-output/*/2026-12-12-*') if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble')}
peers = {m: t for m, t in peers.items() if t.shape[1] == 4}
P = pd.concat({m: t.stack() for m, t in peers.items()}, axis=1)
pm = P.drop(columns='FluSight-baseline', errors='ignore').median(1).unstack()
files = {'cal0, half trees (as 5 Dec)': f'{O}/masked-a-cal0-cs050-20261202/2026-12-12-ACCIDDA-Chromantis.csv',
         'masked A with calendar, full trees': f'{O}/masked-a-20261122/2026-12-12-ACCIDDA-Chromantis.csv',
         'B7, half trees': f'{O}/b7-cs050/2026-12-12-ACCIDDA-Chromantis.csv'}
rows = [dict(model=f'Other teams (median of {P.shape[1] - 1})', US0=pm.loc['US', 0], US3=pm.loc['US', 3], states0=pm.drop('US')[0].sum(),
             states3=pm.drop('US')[3].sum(), falls=int((pm[3] < pm[0]).sum()))]
for k, f in files.items():
    t = med(f); s = t.drop('US'); fall = t.index[t[3] < t[0]]
    x = P.join(t.stack().rename('ours')); pct = x.drop(columns='ours').lt(x.ours, axis=0).mean(1)
    low = sorted({l for (l, h) in pct[pct < 0.10].index if l != 'US'}); high = sorted({l for (l, h) in pct[pct > 0.90].index if l != 'US' and h == 0})
    rows.append(dict(model=k, US0=t.loc['US', 0], US3=t.loc['US', 3], states0=s[0].sum(), states3=s[3].sum(), falls=len(fall),
                     contradicted=int((share.reindex(fall) > 0.6).sum()), contradicted_2wk=int((share2.reindex(fall) > 0.6).sum()),
                     bottom10=len(low), top10_h0=len(high), falling=' '.join(sorted(l for l in fall if l != 'US')), low=' '.join(low)))
T = pd.DataFrame(rows).set_index('model'); T['states3/0'] = T.states3 / T.states0
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(T.drop(columns=['falling', 'low']).round({'US0': 0, 'US3': 0, 'states0': 0, 'states3': 0, 'states3/0': 2}).to_string())
print(T[['falling', 'low']].to_string())
print('signals rising (>5%) in newest week, median share over states:', round(share.median(), 2), '| over two weeks (>10%):', round(share2.median(), 2))
print(ev[['ed', 'ed_2wk', 'adm_raw', 'adm_raw_2wk', 'reporting', 'wastewater', 'ilinet', 'lab_pos']].median().round(3).to_dict())
T.to_csv('production/submissions/2026-12-12/candidates/sanity-20261209.csv')

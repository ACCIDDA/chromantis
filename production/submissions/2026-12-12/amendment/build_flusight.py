"""Amended 12 Dec FluSight file: the 28 Nov state-by-state rule between masked A without calendar inputs, trees at half strength (called "masked A" below), and the median of the other Hub models.

Evidence (production/output/2026-12-09/evidence-20261209.csv, panel data/operational-20261209/processed/panel.npz on Longleaf, reports as of 9 Dec 2026; newest week 5 Dec over 28 Nov):
newest-week growth of flu ED share, NHSN flu admissions x 1.05 (median later revision of a first report), NWSS wastewater
index, ILINet and clinical-lab positivity (the last two through their newest week; a one-week drop below 0.6 is treated as an incomplete
report). A signal is rising if growth > 1.05. Only locations where masked A's week-3 admissions median is below its week-0 median:
  share of rising signals > 0.6 -> median of the other Hub models (quantile by quantile);
  0.4 <= share <= 0.6           -> 50/50 average of masked A and that median;
  share < 0.4                   -> masked A unchanged.
Change from 28 Nov: the US is included in the rule (masked A falls there this week). The same choice applies to both weekly
targets of a location; the peak targets (Peak8) are unchanged. Then any location whose median is in the bottom 10% of the
other models (FluSight-baseline included) at any weekly target and horizon moves one step: masked A -> 50/50 -> peer median.
Other models: merged files in the Hub clone plus the open pull requests downloaded by fetch_pending.py
(FluSight-baseline only if already posted).
"""
import glob
import numpy as np, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-09'
A = 'production/submissions/2026-12-12/amendment'
ab = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('abbreviation').location
ab_inv = {v: k for k, v in ab.items()}
ours = pd.read_csv(f'{O}/combined-masked-a-cal0-cs050-20261202/2026-12-12-ACCIDDA-Chromantis.csv', dtype={'location': str, 'output_type_id': str})
weekly = ours.target.isin(['wk inc flu hosp', 'wk inc flu prop ed visits'])
def load(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d = d[d.target.isin(['wk inc flu hosp', 'wk inc flu prop ed visits']) & (d.output_type == 'quantile') & d.horizon.between(0, 3)].copy()
    d['location'] = d.location.astype(str); d['level'] = d.output_type_id.astype(str).astype(float).round(3)
    return d[d.groupby(['location', 'target', 'horizon'])['level'].transform('nunique') == 23][['location', 'target', 'horizon', 'level', 'value']]
peers, base = [], None
for f in glob.glob(f'{H}/model-output/*/2026-12-12-*') + glob.glob(f'{O}/pending/*/2026-12-12-*'):
    m = f.split('/')[-2]
    if m in ('ACCIDDA-Chromantis', 'FluSight-ensemble'): continue
    if m == 'FluSight-baseline': base = load(f); continue
    peers.append(load(f).assign(model=m))
peers = pd.concat(peers)
pm = peers.groupby(['location', 'target', 'horizon', 'level']).agg(peer=('value', 'median'), models=('model', 'nunique'))
ev = pd.read_csv(f'{O}/evidence-20261209.csv').set_index('state')
ev['adm'] = ev.adm_raw * 1.05; ev.loc[ev.lab_pos < 0.6, 'lab_pos'] = np.nan
SIG = ['ed', 'adm', 'wastewater', 'ilinet', 'lab_pos']
ev['n'] = ev[SIG].notna().sum(1); ev['rising'] = (ev[SIG] > 1.05).sum(1); ev['share'] = ev.rising / ev.n
w0 = ours[weekly].copy(); w0['level'] = w0.output_type_id.astype(float).round(3)
w0 = w0.join(pm, on=['location', 'target', 'horizon', 'level'])
m50 = w0[(w0.level == 0.5) & (w0.target == 'wk inc flu hosp')].pivot_table(index='location', columns='horizon', values='value')
ev['ours0'] = [m50.loc[ab[s], 0] for s in ev.index]; ev['ours3'] = [m50.loc[ab[s], 3] for s in ev.index]
ev['falls'] = ev.ours3 < ev.ours0
ev['choice'] = np.select([ev.falls & (ev.share > 0.6), ev.falls & (ev.share >= 0.4)], ['peer median', '50/50'], 'masked A')
med = pd.concat([peers[peers.level == 0.5]] + ([base[base.level == 0.5]] if base is not None else []))[['location', 'target', 'horizon', 'value']].rename(columns={'value': 'pv'})  # baseline not yet posted on 9 Dec
def build(choice):
    w = w0.copy()
    w['choice'] = w.location.map({ab[s]: c for s, c in choice.items()}).fillna('masked A')
    assert w.loc[w.choice != 'masked A', 'peer'].notna().all()
    new = np.select([w.choice == 'peer median', w.choice == '50/50'], [w.peer, 0.5 * (w.value + w.peer)], w.value)
    w['value'] = np.where(w.target == 'wk inc flu hosp', np.round(new), new)
    return w.sort_values(['location', 'target', 'horizon', 'level'])
choice = ev.choice.to_dict()
step = {'masked A': '50/50', '50/50': 'peer median'}
for it in range(3):
    w = build(choice)
    x = med.merge(w[w.level == 0.5][['location', 'target', 'horizon', 'value']], on=['location', 'target', 'horizon'])
    pct = (x.pv < x.value).groupby([x.location, x.target, x.horizon]).mean()
    low = sorted({ab_inv[l] for (l, _, _) in pct[pct < 0.10].index if l in ab_inv and choice.get(ab_inv[l]) != 'peer median'})
    print('iteration', it, 'bottom-10% locations moved one step:', low)
    if not low: break
    for s in low: choice[s] = step[choice[s]]
ev['final'] = pd.Series(choice)
assert (w.groupby(['location', 'target', 'horizon']).value.diff().dropna() >= 0).all(), 'quantiles not ordered'
out = pd.concat([w[ours.columns], ours[~weekly]])
assert len(out) == len(ours)
out['horizon'] = out.horizon.astype('Int64')
out.to_csv(f'{A}/2026-12-12-ACCIDDA-Chromantis.csv', index=False)
ev[SIG + ['n', 'rising', 'share', 'ours0', 'ours3', 'falls', 'choice', 'final']].to_csv(f'{A}/decision-flusight.csv')
print('other models:', peers.model.nunique(), '| models per peer-median cell (min):', pm.models.min())
print({c: sorted(s for s, v in choice.items() if v == c) for c in ('peer median', '50/50', 'masked A')})
fm = w[(w.level == 0.5) & (w.target == 'wk inc flu hosp')].pivot_table(index='location', columns='horizon', values='value')
print('amended falls by wk3 (admissions):', [ab_inv.get(l, l) for l in fm.index[fm[3] < fm[0]]])
print('US amended medians', fm.loc['US'].tolist(), '| sum of states wk3', int(fm.drop('US')[3].sum()))

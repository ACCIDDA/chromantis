"""Sanity of each candidate on the 2 Dec 2026 reports (reference date 5 Dec): does it fall by week 3, and is each fall defended?

Evidence share = share of a state's signals that rose >5% in the newest week (ED share, admissions x 1.05, wastewater, ILINet,
lab positivity; ../amended/evidence-20261202.csv). A fall (week-3 admissions median below week-0) is 'contradicted' where the
share is > 0.6, 'defended' where it is < 0.4. Other models: the 5 Dec Hub files (merged + open PRs) with full quantile sets.
Past = flu-search main problem (2024-25 and 2025-26 held out in turn, trained on the other seasons of 2022-23..2025-26,
archived Wednesday reports), states/DC WIS of log(1 + admissions), mean of the two seasons, lower is better (protocol.json)."""
import glob, sys, numpy as np, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-02'
ab = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('location').abbreviation
ev = pd.read_csv('production/submissions/2026-12-05/amendment-not-submitted/evidence-20261202.csv').set_index('state')
ev['adm'] = ev.adm_raw * 1.05; ev.loc[ev.lab_pos < 0.6, 'lab_pos'] = np.nan
S = ['ed', 'adm', 'wastewater', 'ilinet', 'lab_pos']
share = ((ev[S] > 1.05).sum(1) / ev[S].notna().sum(1))
def med(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[(d.target == 'wk inc flu hosp') & (d.output_type == 'quantile')]
    d = d[d.horizon.between(0, 3) & (d.output_type_id.astype(float).round(3) == 0.5)]
    t = d.pivot_table(index='location', columns='horizon', values='value'); t.index = [ab.get(i, i) for i in t.index]; return t
peers = {f.split('/')[-2]: med(f) for f in glob.glob(f'{H}/model-output/*/2026-12-05-*') + glob.glob(f'{O}/pending/*/2026-12-05-*')
         if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble')}
P = pd.concat({m: t.stack() for m, t in peers.items()}, axis=1)  # (loc, horizon) x model
pm = P.drop(columns='FluSight-baseline').median(1).unstack()
past = {'mA.Bq.smp.ll1.nm10': .2980, 'mA.ref.B.nm10': .3014, 'mA.Ar.peak.nokinsa.nm10': .3177, 'u.Bq.smp.ll1': .2990, 'u.ref.B': .3015,
        'u.Ar.peak.nokinsa': .3089, 'u.Ar.peak': .3105, 'masked A': .2809, 'mix.candA-unmasked': .2822, 'mix.candB': .2844,
        'B7 (production)': None, 'b7.A_blocks3': .3300, 'b7.B5_confirmed_candidate_1': .3271, 'b7.B_width256': .3015}
files = {'masked A': f'{O}/masked-a-20261122/2026-12-05-ACCIDDA-Chromantis.csv', 'B7 (production)': f'{O}/b7-cs050/2026-12-05-ACCIDDA-Chromantis.csv',
         'masked A without 2022-23': f'{O}/masked-a-no2223-20261202/2026-12-05-ACCIDDA-Chromantis.csv',
         'masked A no calendar, full correction': f'{O}/masked-a-cal0-20261202/2026-12-05-ACCIDDA-Chromantis.csv',
         'masked A no calendar, half correction': f'{O}/masked-a-cal0-20261202-cs050/2026-12-05-ACCIDDA-Chromantis.csv'}
files.update({p.split('/')[-2]: p for p in sorted(glob.glob(f'{O}/candidates/*/2026-12-05-ACCIDDA-Chromantis.csv'))})
rows = [dict(model='Other teams (median)', US0=pm.loc['US', 0], US3=pm.loc['US', 3], states0=pm.drop('US')[0].sum(), states3=pm.drop('US')[3].sum(),
             falls=int((pm[3] < pm[0]).sum()))]
for k, f in files.items():
    t = med(f); s = t.drop('US'); fall = t.index[t[3] < t[0]]
    x = P.join(t.stack().rename('ours')); pct = x.drop(columns='ours').lt(x.ours, axis=0).mean(1)
    low = sorted({l for (l, h) in pct[pct < 0.10].index if l != 'US'})
    rows.append(dict(model=k, past=past.get(k), US0=t.loc['US', 0], US3=t.loc['US', 3], states0=s[0].sum(), states3=s[3].sum(),
                     falls=len(fall), contradicted=int((share.reindex(fall) > 0.6).sum()), defended=int((share.reindex(fall) < 0.4).sum()),
                     bottom10=len(low), defended_states=' '.join(sorted(l for l in fall if share.get(l, 1) < 0.4))))
T = pd.DataFrame(rows).set_index('model'); T['states3/0'] = T.states3 / T.states0
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
print(T[['past', 'US0', 'US3', 'states0', 'states3', 'states3/0', 'falls', 'contradicted', 'defended', 'bottom10', 'defended_states']]
      .sort_values('states3/0', ascending=False).round({'US0': 0, 'US3': 0, 'states0': 0, 'states3': 0, 'states3/0': 2}).to_string())
T.to_csv('production/submissions/2026-12-05/candidates/sanity-20261202.csv')

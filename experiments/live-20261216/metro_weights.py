"""Check sensitivity to trajectory selection, holding each week's two local ED forecasts fixed."""
import numpy as np
import pandas as pd
from score import ROOT, SUB, KEYS, LEVELS

obs = pd.read_csv('production/hubs/flu-metrocast/target-data/latest-data.csv').set_index(KEYS[1:]).observation
ids = [f'S{i}' for i in range(1,101)]
rows = []
for path in sorted(SUB.glob('2026-*/metrocast/winner/*.parquet')):
    def read(p):
        d = pd.read_parquet(p)
        for k in KEYS[:2]:
            d[k] = d[k].astype(str)
        return d.pivot(index=KEYS, columns='output_type_id', values='value')[ids]
    a = read(path).join(obs, how='inner').dropna()
    b = read(next((path.parents[1] / 'fullseason').glob('*.parquet'))).loc[a.index]
    y = a.observation.to_numpy()
    ref = a.index[0][0]
    x, z = a[ids].to_numpy(), b.to_numpy()
    for n in (0,25,50,75,100):
        for seed in range(40):
            rng = np.random.default_rng(seed)
            draws = np.concatenate([x[:,rng.choice(100,n,replace=False)],z[:,rng.choice(100,100-n,replace=False)]],1)
            diff = y-np.quantile(draws,LEVELS,axis=1)
            wis = (2*(LEVELS[:,None]-(diff<0))*diff).mean(0)
            rows.append(dict(ref=ref, short=n, seed=seed, count=len(y), total=wis.sum()))
s = pd.DataFrame(rows)
s.to_csv(ROOT/'scores/metro-resampling.csv', index=False)
t = s.groupby(['seed','short'])[['total','count']].sum()
w = (t.total/t['count']).unstack()
print(w.agg(['mean','min','max']).round(5))
print('wins against 50/50', w.lt(w[50], axis=0).sum().to_dict())

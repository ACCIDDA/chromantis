"""Choose 100 intact paths by proximity to the desired mixture, before reading any outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from chromantis.evaluation.quantiles import LEVELS

IDS = [f'S{i}' for i in range(1,101)]
KEYS = ['reference_date','target_end_date','location','target']
ROOT = Path('production/output/live-20261216/metro')


def load_pair(folder):
    def read(name):
        d = pd.read_parquet(next((folder/name).glob('*.parquet')))
        for k in KEYS[:2]:
            d[k] = d[k].astype(str)
        return d[d.target_end_date <= '2027-06-12'].pivot(index=KEYS, columns='output_type_id', values='value')[IDS]
    a, b = read('winner'), read('fullseason')
    assert len(a) == 4*103 and a.notna().all().all() and b.notna().all().all()
    return a, b


def choose(a, b, n):
    # Approximate the weighted empirical CDF. Score proximity across ALL locations
    # and four horizons. The same IDs are used everywhere, regardless of outcomes.
    x, y = a.to_numpy(), b.loc[a.index].to_numpy()
    mix = np.concatenate([x]*(n//25) + [y]*((100-n)//25), axis=1)
    q = np.quantile(mix, LEVELS, axis=1)
    best = np.inf
    for seed in range(40):
        rng = np.random.default_rng(seed)
        i, j = rng.choice(100,n,replace=False), rng.choice(100,100-n,replace=False)
        paths = np.concatenate([x[:,i], y[:,j]],axis=1)
        dist = np.abs(np.quantile(paths,LEVELS,axis=1)-q).mean()
        if dist < best:
            best, pick = dist, (i,j,seed)
    return pick


def mixture(a, b, n):
    i,j,seed = choose(a,b,n)
    chosen = pd.concat([a.iloc[:,i], b.loc[a.index].iloc[:,j]],axis=1)
    chosen.columns = IDS
    print(a.index[0][0], n, seed)
    return chosen


def draft(n):
    a,b = load_pair(ROOT)
    assert a.index[0][0]=='2026-12-19'
    if n==100:
        d = a
    elif n==50:
        # Reproduce the original equal mix including its fixed seed and splice.
        rng = np.random.default_rng(0)
        i,j = [np.sort(rng.choice(100,50,replace=False)) for _ in range(2)]
        rows = []
        for loc in a.index.get_level_values('location').unique():
            key = ('2026-12-19','2027-01-09',loc,'Flu ED visits pct')
            local = b.loc[b.index.get_level_values('location')==loc]
            rank = np.argsort(b.loc[key].to_numpy())[np.argsort(np.argsort(a.loc[key].to_numpy()))]
            tail = local[local.index.get_level_values('target_end_date')>'2027-01-09'].iloc[:,rank[i]]
            tail.columns = a.columns[i]
            rows.append(tail)
        short = pd.concat([a.iloc[:,i],*rows])
        d = pd.concat([short,b.loc[short.index].iloc[:,j]],axis=1)
        d.columns = IDS
    else:
        d = mixture(a,b,n)
    boundary = d.index.get_level_values('target_end_date').max()
    # Match the rank of the combined path at the join. Use each long path exactly once.
    for loc in d.index.get_level_values('location').unique():
        key = ('2026-12-19',boundary,loc,'Flu ED visits pct')
        ix = (b.index.get_level_values('location')==loc) & (b.index.get_level_values('target_end_date')>boundary)
        order = np.argsort(b.loc[key].to_numpy())[np.argsort(np.argsort(d.loc[key].to_numpy()))]
        b.loc[ix,:] = b.loc[ix].to_numpy()[:,order]
    table = pd.concat([d, b[b.index.get_level_values('target_end_date')>boundary]])
    assert table.shape==(26*103,100) and table.index.is_unique
    df = table.rename_axis(columns='output_type_id').stack().rename('value').reset_index()
    df['output_type']='sample'
    for k in KEYS[:2]:
        df[k] = pd.to_datetime(df[k]).dt.date
    df.to_parquet(ROOT/f'ed-{n}.parquet',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('weight',type=int,choices=(50,75,100))
    draft(parser.parse_args().weight)

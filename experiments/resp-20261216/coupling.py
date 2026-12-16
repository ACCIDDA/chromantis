"""Use pooled flu tree marginals to recalibrate complete draws from the holiday network."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fall import LEVELS, OUT, scores
from trajectory import draw_bank, files, metrics
from trees import ROOT as TREES, P, VIEWS, BAGS, GRID, JOBS, STEPS

ROOT = Path('data/experiments/rp16-coupling')
CASES = list(product(P.folds,VIEWS))


def tree_quantiles(season,view):
    # Average the two learning rates and later stopping points for small change trees.
    forecasts = []
    for rate,bag in product([.04,.10],BAGS):
        j = GRID.index(('change',7,rate))
        index = JOBS.index((season,bag,j))
        with np.load(TREES/f'pred-{index}.npz') as f:
            forecasts.append(f['q'][[STEPS.index(k) for k in (140,260)],VIEWS.index(view)].mean(0))
    q = np.mean(forecasts,axis=0)
    assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
    return q


def map_draws(draws, q):
    """Replace each marginal via a monotone map, keeping each member's identity across all cells."""
    assert draws.shape[1:]==q.shape[:-1] and q.shape[-1]==len(LEVELS)
    n = len(draws)
    u = (np.arange(n)+.5)/n
    # Constant tails beyond the 1st and 99th percentiles. The randomized
    # simulation order also gives a common stable tie-break across weeks.
    k = np.searchsorted(LEVELS,u).clip(1,len(LEVELS)-1)
    weight = ((u-LEVELS[k-1])/(LEVELS[k]-LEVELS[k-1])).clip(0,1).astype('float32')
    z = np.moveaxis((1-weight)*q[...,k-1]+weight*q[...,k],-1,0)
    order = np.argsort(draws,axis=0,kind='stable')
    mapped = np.empty_like(draws)
    np.put_along_axis(mapped,order,z,axis=0)
    return mapped


def alternatives(x, q, fresh):
    mapped = map_draws(x,q)
    # One weight per location for the whole path, shared by admissions and ED.
    for name,w in [('neural',0.),('tree',1.),('half',.5),('gaps',(~fresh).astype('float32')),
                   ('soft',np.where(fresh,.25,.75).astype('float32'))]:
        y = (1-w)*x + w*mapped
        y[:,:,0] = np.floor(y[:,:,0].clip(min=0)+.5)
        y[:,:,1] = y[:,:,1].clip(0,.25)
        yield name,y


def collect(season,view):
    ROOT.mkdir(exist_ok=True,parents=True)
    with np.load(TREES/f'{season}-test.npz') as f:
        fixed = {k:f[k] for k in ('age','locations','targets','truth','mask','dates')}
    q = tree_quantiles(season,view)
    draws = draw_bank(files(None,season,view),fixed,view,continuous=True)
    assert draws.shape[0]==len(q)==len(fixed['dates'])
    locs = fixed['locations']
    rows,paths,examples = [],[],{}
    keep = np.random.default_rng(968).choice(draws.shape[1],128,replace=False)
    for i,day in enumerate(fixed['dates'][:,0]):
        # In both views classify availability before any retrospective fills.
        fresh = (fixed['age'][i]==0).all(0)
        for name,z in alternatives(draws[i],q[i],fresh):
            examples.setdefault(name,[]).append(z[keep].copy())
            quantiles = np.quantile(z,LEVELS,axis=0)
            quantiles[:,:,0] = np.floor(quantiles[:,:,0]+.5)
            for c,target in enumerate(fixed['targets']):
                valid = fixed['mask'][i,:,c]
                obs = fixed['truth'][i,:,c]
                h,l = np.nonzero(valid)
                if not len(h):
                    continue
                info = dict(model=name,target=target,ref=day)
                r = scores(quantiles[:,h,c,l].T,obs[h,l],c==0)
                rows.append(r.assign(**info,location=locs[l],h=h,fresh=fresh[l]))
                take = valid.all(0) & (locs!='US')
                if take.any():
                    r = metrics(z[:,:,c].transpose(2,0,1)[take],obs.T[take],c==0)
                    paths.append(r.assign(**info,location=locs[take],fresh=fresh[take]))
    base = ROOT/f'{season}-{view}'
    np.savez_compressed(str(base)+'-sample.npz',**{k:np.stack(v) for k,v in examples.items()},
                        **fixed,member=keep)
    pd.concat(paths).to_csv(str(base)+'-paths.csv.gz',index=False)
    pd.concat(rows).to_csv(str(base)+'-weekly.csv.gz',index=False)
    print(season,view,len(draws),'issues',flush=True)


def summarize(data, keys, columns):
    assert data.groupby(keys).model.nunique().eq(5).all()
    assert not data.duplicated([*keys,'model']).any()
    out = []
    for group,sel in [('all',data.location!='US'),('both_fresh',data.fresh & (data.location!='US')),
                      ('gap',~data.fresh & (data.location!='US')),('US',data.location=='US')]:
        a = data[sel]
        if a.empty:
            continue
        by = a.groupby('model')
        means = by[columns].mean()
        means['group'] = group
        means['n'] = by.size()
        if 'wis' in columns:
            # Omit an entire issue, including every location and horizon.
            week = a.groupby(['ref','model']).wis.sum().unstack()
            left = week.sum()-week
            rel = left.div(left.neural,axis=0)-1
            means['omit_min_pct'] = 100*rel.min()
            means['omit_max_pct'] = 100*rel.max()
        out.append(means.reset_index())
    return pd.concat(out)


def rank():
    rows,paths = [],[]
    ref = pd.read_csv(OUT/'flu-trajectories.csv')
    for season,view in CASES:
        base = ROOT/f'{season}-{view}'
        for name in ['weekly','paths']:
            d = pd.read_csv(str(base)+f'-{name}.csv.gz')
            for target,g in d.groupby('target'):
                info = dict(target=target,season=season,inputs=view)
                if name=='paths':
                    cols = ['peak_week_rps','peak_wis','peak_logwis','total_wis','total_logwis',
                            'interior_brier','interior_prob','interior_actual','later_brier']
                    a = summarize(g,['ref','location'],cols)
                    old = ref[(ref.season==season)&(ref.inputs==view)&(ref.name=='existing-holidays')
                              &(ref.target==target)&(ref.kind=='intact')].iloc[0]
                    base_row = a[(a.group=='all')&(a.model=='neural')].iloc[0]
                    np.testing.assert_allclose(base_row[cols].to_numpy(float),old[cols].to_numpy(float),atol=1e-6)
                    assert old.n==base_row.n
                    paths.append(a.assign(**info))
                else:
                    cols = ['wis','logwis','bias','c50','c90','width90']
                    for period,part in [('all',g),('later',g[g.h>=2]),*[(f'h{h}',g[g.h==h]) for h in range(4)]]:
                        a = summarize(part,['ref','location','h'],cols)
                        rows.append(a.assign(**info,period=period))
    result = pd.concat(rows)
    result.to_csv(OUT/'flu-coupled-weekly.csv',index=False)
    pd.concat(paths).to_csv(OUT/'flu-coupled-paths.csv',index=False)
    print(result[(result.period=='all')&(result.group=='all')].pivot(
        index=['target','season','inputs'],columns='model',values='wis').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = []
        for i,(season,view) in enumerate(CASES):
            for f in files(None,season,view):
                assert f.exists(), f
            if not (ROOT/f'{season}-{view}-weekly.csv.gz').exists():
                todo.append(i)
        print(len(CASES),'season and input combinations,',len(todo),'remaining')
        print(','.join(map(str,todo)))

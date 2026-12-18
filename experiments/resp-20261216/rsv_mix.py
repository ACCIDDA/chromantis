"""Fresh-seed check of the RSV blend selected on rp16-rsv-context.

The primary network averages four-neighbor and US context, without a season
summary. Compare 25% trees for admissions and 50% for ED with the original
neural partners, and against the same new network without trees on current
reports. All four weeks use the same complete path. Also test neighbors alone.
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from fall import OUT
from issue_uncertainty import compare
from refit import path_scores, weekly
from seasons import PROBLEM, read_model
from strict import reference

ROOT = Path('data/experiments/rp16-rsv-delays')
NAMES = [f'{rate}.{spatial}.original' for rate,spatial in product(('base','slow'),('near','half'))]


SAVED = ('previous','previous_fallback','neural','split','short_gap','tree')


def mixtures(fixed,network,tree):
    # Prior policy pairs four neural models and the original neighbor GRU
    # for admissions, and uses the neighbor GRU alone for ED.
    current = (fixed['age'][:,0]==0)[None,:,None,None,:]
    def rule(gru,weight):
        a = (fixed['rsv']+gru)/2
        a[:,:,:,1] = gru[:,:,:,1]
        q = (1-weight)*a+weight*tree
        q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
        return q
    old = rule(fixed['neighbors'],0.)
    out = dict(previous=old,previous_fallback=np.where(current,old,tree),
               tree=tree,network=network,parent=fixed['rsv'],half=fixed['half'])
    for k,w in [('neural',0.),('quarter',.25),('equal',.5),('split',np.array([.25,.5])[:,None])]:
        out[k] = np.where(current,rule(network,w),tree)
    # One missed admission report still leaves recent growth information.
    # With absent history or a longer delay keep the original tree fallback.
    late = (fixed['age'][:,0]==1)[None,:,None,None,:]
    q = (tree+network)/2
    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    out['short_gap'] = np.where(late,q,out['split'])
    return out


def inputs(s,v):
    folder = ROOT.with_name('rp16-resp-trees-confirm')/f'rsv-{s}'
    with np.load(reference('rsv',s,v)) as f,np.load(folder/'test.npz') as t, np.load(folder/f'{v}-weekly.npz') as z:
        fixed = dict(f,half=z['half'],past=t['past'])
        np.testing.assert_array_equal(f['dates'],t['dates'])
        np.testing.assert_array_equal(f['rsv'],z['parent'])
        assert (f['age'][:,0]==f['age'][:,0,:1]).all()
        return fixed,z['outages-7']


def pilot():
    """Average losses across rates at each date before comparing policies."""
    rows,tests = [],[]
    for s,v,spatial in product(PROBLEM.folds,('archived','reported'),('near','half')):
        fixed,tree = inputs(s,v)
        info = dict(season=s,inputs=v,spatial=spatial)
        weeks = []
        for rate in ('base','slow'):
            folder = ROOT.with_name('rp16-rsv-context')/'paired'/f'{rate}.code0.changes.{spatial}'
            with np.load(folder/f'rsv-{s}-{v}.npz') as f:
                for k in ('dates','targets','locations'):
                    np.testing.assert_array_equal(f[k],fixed[k])
                models = mixtures(fixed,f['q'],tree)
            for k,q in models.items():
                r,w = weekly(q,fixed,dict(model=k,rate=rate,**info))
                rows.extend(r)
                weeks.extend(w)
        current = pd.Series(fixed['age'][:,0,0]==0,index=pd.to_datetime(fixed['dates'][:,0]))
        for target,d in pd.concat(weeks).groupby('target'):
            by = d.groupby(['ref','model'])
            assert by.size().eq(2).all() and by.n.nunique().eq(1).all()
            g = by[['n','wis','logwis']].mean().reset_index()
            for group in ('all','current'):
                n = g.n if group=='all' else g.n.where(g.ref.map(current),0)
                for metric in ('wis','logwis'):
                    if g[metric].isna().any():
                        continue
                    pairs = [('split',k) for k in models if k!='split']
                    for row in compare(g.assign(n=n),pairs,metric,target=target,group=group,**info):
                        tests.append(dict(row,issues=g.ref[n>0].nunique()))
    pd.DataFrame(rows).to_csv(OUT/'rsv-blend-pilot.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'rsv-blend-pilot-uncertainty.csv',index=False)


def collect(name,season,view,paths,draws,seeds):
    fixed,tree = inputs(season,view)
    q = read_model(paths,fixed['dates'][:,0],fixed['locations'],fixed['targets'])
    models = mixtures(fixed,q,tree)
    folder = ROOT/'blend'/name/f'{season}-{view}'
    folder.mkdir(parents=True,exist_ok=True)
    if view=='archived':
        from rsv_holiday import compare as holiday
        holiday(fixed,models['short_gap'],draws,season,name.split('.')[0],folder,True)
    rows,weeks,stats = [],[],[]
    for k,p in models.items():
        r,w = weekly(p,fixed,dict(model=k))
        rows.extend(r)
        weeks.extend(w)
    pd.DataFrame(rows).to_csv(folder/'weekly.csv',index=False)
    pd.concat(weeks).to_csv(folder/'issues.csv',index=False)
    ids = np.random.default_rng(968).choice(4096,128,replace=False)
    assert draws.shape==(len(fixed['dates']),4096,4,2,52)
    saved = {k:[] for k in SAVED}
    for i,x in enumerate(draws):
        order = x.argsort(axis=0,kind='stable')
        window = {k:fixed[k][i:i+1] for k in ('dates','mask','truth','past')}
        window.update({k:fixed[k] for k in ('locations','targets')})
        for k in saved:
            z = match_quantiles(order,models[k][:,i])
            saved[k].append(z[ids])
            if window['mask'][0].all(0).any():
                stats.append(path_scores(z[None],window,dict(model=k)))
    np.savez_compressed(folder/'examples.npz',**{k:np.stack(v) for k,v in saved.items()},
        member=ids,seeds=seeds,**{k:fixed[k] for k in ('dates','mask','truth','locations','targets','past','age')})
    pd.concat(stats).to_csv(folder/'paths.csv.gz',index=False)


def rank():
    from outage_switch import ages
    rows,states,tests = [],[],[]
    for s,v,name in product(PROBLEM.folds,('archived','reported'),NAMES):
        folder = ROOT/'blend'/name/f'{s}-{v}'
        info = dict(season=s,inputs=v,name=name)
        rows.append(pd.read_csv(folder/'weekly.csv').assign(**info))
        w = pd.read_csv(folder/'issues.csv')
        p = pd.read_csv(folder/'paths.csv.gz')
        assert p.groupby(['target','ref','location']).model.nunique().eq(len(SAVED)).all()
        p = p[p.location!='US']
        a = ages('rsv',s).set_index('ref').age
        assert p.ref.isin(a.index).all()
        for group in ('all','current','one_late'):
            def get(d):
                if group=='all':
                    return d
                age = 1 if group=='one_late' else 0
                return d[d.ref.map(a)==age]
            keys = ['target','model']
            active = get(p).groupby(keys)
            states.append(active.mean(numeric_only=True).assign(n=active.size(),n_rising=active.rising.sum(),
                          group=group,**info).reset_index())
            if group=='one_late':
                continue  # Only 1–3 dates in a season, too few to resample.
            for target,d in get(w).groupby('target'):
                z = get(p[p.target==target])
                for metric in ['wis','logwis','direction_rps','peak_week_rps','peak_wis','large_brier','reversal_brier']:
                    if metric in ('wis','logwis'):
                        by = d.set_index(['ref','model'])[['n',metric]]
                    else:
                        x = z.dropna(subset=[metric]).groupby(['ref','model'])
                        by = x[metric].mean().to_frame().assign(n=x.size())
                    if by.empty or by[metric].isna().all():
                        continue
                    dates = pd.date_range(w.ref.min(),w.ref.max(),freq='7D').strftime('%Y-%m-%d')
                    models = by.index.get_level_values('model').unique()
                    idx = pd.MultiIndex.from_product([dates,models],names=['ref','model'])
                    full = by.reindex(idx,fill_value=0).reset_index()
                    pairs = [('split',k) for k in models if k!='split']
                    for row in compare(full,pairs,metric,target=target,group=group,**info):
                        tests.append(dict(row,issues=by.index.get_level_values('ref').nunique()))
    pd.concat(rows).to_csv(OUT/'rsv-blend-weekly.csv',index=False)
    pd.concat(states).to_csv(OUT/'rsv-blend-paths.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'rsv-blend-uncertainty.csv',index=False)
    for key in ('weeks','paths'):
        frames = [pd.read_csv(ROOT/'blend'/name/f'{s}-archived'/f'holiday-{key}.csv').assign(network=name)
                  for name,s in product(NAMES,PROBLEM.folds)]
        pd.concat(frames).to_csv(OUT/f'rsv-holiday-confirm-{key}.csv',index=False)

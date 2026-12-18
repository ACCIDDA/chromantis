"""Can one native path network plus pooled trees replace the larger blends?

The same rule for all three diseases. Use one quarter tree weight for
admissions and one half for ED. Use only trees when admissions are late.
Preserve ranks from continuous trajectories when projecting to tree
quantiles. Compare averaging values inside each path with pooling intact
draws, and a transition toward trees for ED at longer horizons. The
previous three windows motivated the choices. Repeat at both learning rates.
"""
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, OUT
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark, views
from issue_uncertainty import compare
from refit import path_scores, recent_rise, sampled_quantiles, weekly
from shortlist import FRESH, PROBLEM, ROOT, candidates
from trajectory import draw_bank, files, round_draws

DEST = ROOT/'rp16-direct'
SPEC = dict(flu=('gap-confirm','base.weekly.ed','gap_blend'),
            rsv=('delays','base.near.original','rsv_short_gap'),
            covid=('amplitude','growth.base.paths.changes.admissions','scaled_quarter'))
CASES = [(d,s,v,r) for d in SPEC for s in (*PROBLEM.folds,SEASON)
         for v in (views(d) if s==SEASON else ['archived','reported']) for r in ('base','slow')]


def inputs(d,s,v,rate,source=None):
    study,model,blend = SPEC[d]
    model = model.replace('base',rate)
    root = ROOT/f'rp16-{d}-{source or study}'
    refit = ROOT/f'rp16-{d}-refit'
    def job(folder):
        entry, = [j for j in read_jobs(folder) if j['name']==model]
        return entry
    original,new = job(root),job(refit)
    assert original['scenario']==new['scenario']
    if s!=SEASON:
        f,m = candidates(d,s,v,FRESH[d])
        x = draw_bank(files(original,s,v,root),f,v,continuous=True)
        seeds = original['seeds']
    else:
        with np.load(benchmark(d,v)) as z:
            f = dict(z)
        f['past'] = recent_rise(snapshots(d,v),f['age'])
        with np.load(refit/'fall'/f'{v}-quantiles.npz') as z:
            for k in ('locations','targets','age','dates','past'):
                np.testing.assert_array_equal(z[k],f[k])
            m = dict(z)
        runs = []
        seeds = new['seeds']
        for seed in seeds:
            with np.load(refit/'fall'/model/v/f's{seed}.npz') as z:
                assert z['seed']==seed and z['scenario']==new['scenario']
                np.testing.assert_array_equal(z['target_dates'].astype('datetime64[D]'),f['dates'])
                np.testing.assert_array_equal(z['locations'],f['locations'])
                runs.append(z['samples'])
        x = np.concatenate(runs,axis=1)
    assert x.shape==(len(f['dates']),4096,4,2,52) and np.isfinite(x).all()
    tree = 'scaled_trees' if d=='covid' else 'tree'
    return f,x,seeds,m[tree],m[blend]


def variants(x,tree,prior,age,d):
    order = x.argsort(axis=0,kind='stable')
    y = match_quantiles(order,tree)
    x = round_draws(x[None].copy(),d)[0].astype(float)
    yield 'native',x
    yield 'tree',y
    yield 'previous',match_quantiles(order,prior)
    # The availability trigger is observed before fills on both evaluations.
    late = (age[0]!=0)[None,None,None,:]
    routed = np.where(late,y,x)
    yield 'switch',routed
    yield 'equal',round_draws(((routed+y)/2)[None],d)[0]
    yield 'pool',np.concatenate([routed,y])
    weights = np.array([.25,.50])[:,None]
    def combine(z,w):
        return round_draws(((1-w)*z+w*y)[None],d)[0]
    yield 'no_fallback',combine(x,weights)
    yield 'shared',combine(routed,weights)
    ramp = np.broadcast_to(weights,(4,2,1)).copy()
    ramp[:,1,0] = [0,.5,1,1]
    yield 'ramp',combine(routed,ramp)


def collect(dest,d,s,v,r):
    dest.mkdir(exist_ok=True,parents=True)
    f,x,seeds,tree,prior = inputs(d,s,v,r)
    saved,quantiles,paths = {},{},[]
    member = np.random.default_rng(1612).choice(4096,128,replace=False)
    for i,raw in enumerate(x):
        window = {k:f[k][i:i+1] for k in ('mask','truth','dates','past','age')}
        window.update({k:f[k] for k in ('locations','targets')})
        valid = window['mask'][0].all(0).any()
        for name,z in variants(raw,tree[:,i],prior[:,i],f['age'][i],d):
            q = sampled_quantiles(z[None])[:,0]
            if name in ('tree','previous'):
                np.testing.assert_array_equal(q,tree[:,i] if name=='tree' else prior[:,i])
            quantiles.setdefault(name,[]).append(q)
            if v=='archived' and name in ('native','tree','shared','ramp','previous'):
                saved.setdefault(name,[]).append(z[member])
            if valid:
                paths.append(path_scores(z[None],window,dict(model=name)))
    if saved:
        np.savez_compressed(dest/'examples.npz',member=member,seeds=seeds,levels=LEVELS,
            **{k:np.stack(a) for k,a in saved.items()},
            **{k:f[k] for k in ('dates','locations','targets','truth','mask','age','past')})
    rows,weeks = [],[]
    for name,q in quantiles.items():
        a,b = weekly(np.stack(q,axis=1),f,dict(model=name))
        rows.extend(a)
        weeks.extend(b)
    # Check against the independently saved scores before publishing a comparison.
    study,template,blend = SPEC[d]
    name = template.replace('base',r)
    tree_name = 'scaled_trees' if d=='covid' else 'tree'
    if s==SEASON:
        refs = native = pd.read_csv(OUT/f'rp16-{d}-refit-weekly.csv')
        name = 'draws.'+name
    else:
        refs = pd.read_csv(OUT/f'{d}-shortlist-confirmation.csv').query('season==@s')
        native = pd.read_csv(OUT/f'rp16-{d}-{study}-draws-weekly.csv').query('season==@s')
    def state_scores(df,k):
        return df[(df.group=='states')&(df.model==k)].sort_values('target')[['n','wis']].to_numpy()
    for key,frame,label in [('native',native,name),('tree',refs,tree_name),('previous',refs,blend)]:
        np.testing.assert_allclose(state_scores(pd.DataFrame(rows),key),state_scores(frame[frame.inputs==v],label))
    pd.concat(weeks).to_csv(dest/'issues.csv',index=False)
    data = pd.concat(paths,ignore_index=True)
    data.to_csv(dest/'scores.csv.gz',index=False)
    by = data.assign(area=np.where(data.location=='US','US','states')).groupby(['model','target','area','ref'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(dest/'paths.csv')
    pd.DataFrame(rows).to_csv(dest/'weekly.tmp.csv',index=False)
    (dest/'weekly.tmp.csv').replace(dest/'weekly.csv')


def rank():
    changes = []
    for kind in ('weekly','issues','paths'):
        data = pd.concat(pd.read_csv(DEST/'-'.join(case)/f'{kind}.csv').assign(
            disease=case[0],season=case[1],inputs=case[2],rate=case[3]) for case in CASES)
        keys = ['season','inputs','target']
        extra = ['group'] if kind=='weekly' else ['area','ref'] if kind=='paths' else ['ref']
        by = data.groupby(keys+extra)
        assert by.n.nunique().eq(1).all() and by.size().eq(2*data.model.nunique()).all()
        data.to_csv(OUT/f'direct-{kind}.csv',index=False)
        if kind=='weekly':
            continue
        if kind=='paths':
            data = data[data.area=='states']
        for (s,v,t),g in data.groupby(keys):
            metrics = ['wis','logwis'] if kind=='issues' else ['peak_week_rps','peak_wis','reversal_brier','direction_rps']
            pairs = [('shared',m) for m in g.model.unique() if m!='shared']
            pairs.extend([('equal','pool'),('ramp','shared'),('switch','tree'),('native','tree')])
            for metric in metrics:
                if g[metric].isna().all():
                    continue
                n = 'n_rising' if metric=='direction_rps' else 'n'
                by = g.groupby(['ref','model'])
                assert by[n].nunique().eq(1).all()
                z = by[[metric,n]].mean().rename(columns={n:'n'}).reset_index()
                z['ref'] = pd.to_datetime(z.ref)
                assert z.loc[z.n>0,metric].notna().all()
                if z.loc[z.n>0,'ref'].nunique()<5:
                    continue
                dates = pd.date_range(z.ref.min(),z.ref.max(),freq='7D')
                full = pd.MultiIndex.from_product([dates,z.model.unique()],names=['ref','model'])
                z = z.set_index(['ref','model']).reindex(full).fillna(0).reset_index()
                changes.extend(compare(z,pairs,metric,season=s,inputs=v,target=t))
    pd.DataFrame(changes).to_csv(OUT/'direct-comparisons.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        case = CASES[int(sys.argv[2])]
        dest = DEST/'-'.join(case)
        if not (dest/'weekly.csv').exists():
            collect(dest,*case)
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,c in enumerate(CASES) if not (DEST/'-'.join(c)/'weekly.csv').exists()]
        print(len(CASES),'saved ensembles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

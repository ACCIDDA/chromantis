"""Use the archived ED release age to choose a four-week COVID ED forecast.

This is exploratory. The timing and weights were chosen after looking at the
three retrospective windows. All comparisons use existing fitted forecasts.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fall import OUT, scores
from fall_inputs import SEASON
from fall_tasks import benchmark
from issue_uncertainty import compare
from strict import reference
from trajectory import direction, metrics

ROOT = Path('data/experiments/rp16-resp-trees')
FOLDS = ['2024-2025','2025-2026']


def blend(half,change,outage,age):
    """Inputs are [issue, quantile or member, week, location], all ED shares."""
    fresh = (age==0)[:,None,None,:]
    equal = .5*(half+outage)
    transition = np.array([0.,.5,1.,1.])[:,None]
    # Equal ranks link all three distributions for each task. Interpolate
    # the values of each intact draw without ever choosing a new member.
    late = (1-transition)*half + transition*change
    return dict(half=half,change=change,outage=outage,equal=equal,
                by_age=np.where(fresh,change,outage),
                later=np.where(fresh,late,outage),
                later_equal=np.where(fresh,late,equal),
                later_masked=np.where(fresh,(1-transition)*half+transition*outage,outage))


def weekly_models(fixed,q):
    parts = [np.swapaxes(q[k][:,:,:,1],0,1) for k in ('half','change-7','outages-7')]
    models = blend(*parts,fixed['age'][:,1])
    for x in models.values():
        assert np.isfinite(x).all() and (np.diff(x,axis=1)>=0).all()
    return models


def delayed_rises(fixed,prior,tree):
    """When ED rose and is a week late, move halfway toward the gap-trained trees.

    Compare moving all ED quantiles by one common ratio with moving each
    quantile separately. The ratio uses four-week means of the medians and
    a 0.01 percentage point offset. No state borrows future observations.
    """
    take = (fixed['age'][:,1]==1) & np.isfinite(fixed['past'][:,1])
    a,b = prior[:,:,:,1],tree[:,:,:,1]
    middle = len(a)//2
    start,goal = a[middle].mean(1),b[middle].mean(1)
    ratio = (1+.5*(goal-start)/(start+.0001)).clip(.5,2.)
    out = {}
    for name,ed in [('lag_scale',a*ratio[:,None,:]),('lag_mix',(a+b)/2)]:
        q = prior.copy()
        q[:,:,:,1] = np.where(take[:,None,:],ed,a)
        assert np.isfinite(q).all() and q.min()>=0 and q[:,:,:,1].max()<=1
        out[name] = q
    return out


def path_pilot(fixed,folder,view):
    # Same 128 indices extracted after matching all 23 quantiles on a common
    # bank of 4096 held-out draws or 8192 four-season draws. Never resample.
    with np.load(folder/f'{view}-paths.npz') as z:
        for k in ('age','locations','mask','dates','targets'):
            np.testing.assert_array_equal(z[k],fixed[k])
        parts = [z[k][:,:,:,1] for k in ('half','change-7','outages-7')]
        past = z['past'][:,1]
    assert parts[0].shape[1]==128
    models = blend(*parts,fixed['age'][:,1])
    keep = fixed['mask'][:,:,1].all(1)&(fixed['locations']!='US')
    i,l = np.nonzero(keep)
    y = fixed['truth'][i,:,1,l]
    v = past[i,l]
    rise = np.isfinite(v)
    rows = []
    for name,draws in models.items():
        x = draws[i,:,:,l]
        s = metrics(x,y,False)
        for col,val in direction(x[rise],y[rise],v[rise],False).items():
            s.loc[rise,col] = val.astype(float)
        rows.append(s.assign(model=name,ref=fixed['dates'][i,0],rising=rise,
                             current=fixed['age'][i,0,l]==0,fresh=fixed['age'][i,1,l]==0))
    return pd.concat(rows,ignore_index=True)


def evaluate(root,season,view):
    path = benchmark('covid',view) if season==SEASON else reference('covid',season,view)
    folder = root/f'covid-{season}'
    with np.load(path) as f,np.load(folder/f'{view}-weekly.npz') as q:
        fixed = dict(f)
        np.testing.assert_array_equal(q['parent'],fixed['covid'])
        models = weekly_models(fixed,q)
        for name,key in [('parent','parent'),('national','original_gru')]:
            models[name] = np.swapaxes(q[key][:,:,:,1],0,1)
    if season==SEASON:
        models['submitted'] = np.swapaxes(fixed['submitted'][:,:,:,1],0,1)
    i,h,l = np.nonzero(fixed['mask'][:,:,1])
    y = fixed['truth'][i,h,1,l]
    data = []
    for name,q in models.items():
        s = scores(q[i,:,h,l],y,False)
        data.append(s.assign(model=name,ref=fixed['dates'][i,0],h=h,US=fixed['locations'][l]=='US',
                             current=fixed['age'][i,0,l]==0,fresh=fixed['age'][i,1,l]==0))
    df = pd.concat(data,ignore_index=True)
    weekly = df[~df.US]
    yield 'weekly',weekly,['wis']
    yield 'US',df[df.US],['wis']
    for j in range(4):
        yield f'h{j}',weekly[weekly.h==j],['wis']
    if view!='reported':
        yield 'pilot',path_pilot(fixed,folder,view),['peak_week_rps','peak_wis','large_brier','direction_rps','change_wis']


def main():
    summaries,tests = [],[]
    for root in [ROOT,ROOT.with_name(ROOT.name+'-confirm')]:
        first = root==ROOT
        for season in FOLDS+([] if first else [SEASON]):
            views = ['archived'] if first else ['archived','thursday' if season==SEASON else 'reported']
            for view in views:
                for measure,d,metrics_ in evaluate(root,season,view):
                    periods = dict(all=d.ref.notna(),current=d.current,fresh=d.current&d.fresh,delayed=d.current&~d.fresh)
                    for period,take in periods.items():
                        g = d[take]
                        if g.empty:
                            continue
                        info = dict(season=season,view=view,training='initial' if first else 'repeat',
                                    measure=measure,period=period)
                        by = g.groupby('model')
                        cols = metrics_ if measure=='pilot' else ['wis','bias','mae','c50','c90','width90']
                        stats = by[cols].mean().assign(**info,n=by.size(),weeks=by.ref.nunique())
                        if measure=='pilot':
                            stats['n_rising'] = by.rising.sum()
                        summaries.append(stats.reset_index())
                        if period not in ('current','all') or measure not in ('weekly','pilot','h0','h3'):
                            continue
                        for metric in metrics_:
                            x = g.dropna(subset=[metric])
                            if x.ref.nunique()<5:
                                continue
                            by = x.groupby(['ref','model'])
                            means = by[metric].mean().to_frame().assign(n=by.size())
                            idx = pd.MultiIndex.from_product([pd.date_range(x.ref.min(),x.ref.max(),freq='7D'),
                                                              g.model.unique()],names=['ref','model'])
                            full = means.reindex(idx,fill_value=0).reset_index()
                            pairs = [(a,b) for a in ['later','later_equal','later_masked','by_age','equal']
                                     for b in ['half','change','outage','submitted','national'] if b in stats.index]
                            for row in compare(full,pairs,metric,**info):
                                tests.append(dict(row,issues=x.ref.nunique()))
    results = pd.concat(summaries,ignore_index=True)
    results.to_csv(OUT/'covid-ed-age.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'covid-ed-age-uncertainty.csv',index=False)
    print(results.query("period=='current' and measure=='weekly'").pivot(
        index=['season','training','view','n'],columns='model',values='wis').round(5).to_string())


if __name__=='__main__':
    main()

"""Give the fixed weekly flu blend complete trajectories without changing its 23 issued quantiles."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri

from chromantis.experiment.planner import read_jobs
from coupling import CASES, tree_quantiles
from fall import LEVELS, OUT
from fall_inputs import SEASON
from fall_tasks import benchmark
from fall_trees import tree_quantiles as fall_trees
from issue_uncertainty import compare
from refit import path_scores, reference_draws, weekly
from strict import DEST
from trajectory import draw_bank, files

CONFIRM = os.getenv('CONFIRM')=='1'
ROOT = Path('data/experiments')/('rp16-blend-confirm' if CONFIRM else 'rp16-blend')
STUDY = ROOT.with_name('rp16-flu-confirm' if CONFIRM else 'rp16-flu-changes')
CONTROL,CHANGE = 'base.shared.change0','base.weekly.change2'
JOBS = [(s,v,k) for s,v in CASES for k in [CONTROL,CHANGE]]
PERSISTENCE = os.getenv('PERSISTENCE')=='1'
if PERSISTENCE:
    ROOT = ROOT.with_name('rp16-blend-persistence')
    STUDY = ROOT.with_name('rp16-flu-persistence')
    CONTROL,CHANGE = 'base.shared','base.independent.pairs'
    TEMPLATES = [job['name'] for job in read_jobs(STUDY)]
    JOBS = [(s,v,k) for s,v in CASES for k in TEMPLATES]
elif not CONFIRM:
    JOBS.append((SEASON,'archived','holidays'))


def smooth_orders(order,weights):
    """Shrink each member's weekly rank deviations toward its own four-week trend."""
    n = len(order)
    assert order.shape[1:3]==(4,2)
    rank = np.empty_like(order)
    np.put_along_axis(rank,order,np.arange(n)[:,None,None,None],axis=0)
    z = ndtri((rank+.5)/n)
    time = (np.arange(4)-1.5)[:,None,None]
    level = z.mean(1,keepdims=True)
    trend = level + time*(z*time).sum(1,keepdims=True)/(time**2).sum()
    for name,(admissions,ed) in weights.items():
        w = np.array([admissions,ed])[:,None]
        center = level if name=='mean' else trend
        yield name,np.argsort(z+w*(center-z),axis=0,kind='stable')


# Chosen on 128 retained draws per issue, before the fresh-seed comparison.
# Primary: shrink 3/8 for admissions and 5/8 for ED. Compare to one common
# strength, to pulling toward a flat rank, and to the unchanged path ranks.
SMOOTH = {'trend':(.375,.625),'shared_trend':(.5,.5),'mean':(.375,.625)}


def match_quantiles(order,q):
    """Apply a monotone transformation in each cell, keeping whole template members together."""
    n = len(order)
    assert q.shape==(len(LEVELS),*order.shape[1:]) and np.isfinite(q).all()
    assert (np.diff(q,axis=0)>=0).all() and (q[:,:,0]==np.floor(q[:,:,0])).all()
    # Pin both order statistics straddling each quantile. Linear interpolation
    # between knots, constant tails outside the 1st and 99th percentiles.
    ranks = np.asarray(LEVELS)*(n-1)
    low,high = np.floor(ranks).astype(int),np.ceil(ranks).astype(int)
    assert (low[1:]>high[:-1]).all()
    sorted_values = np.empty(order.shape,dtype=float)
    sorted_values[:low[0]] = q[0]
    for k,(a,b) in enumerate(zip(low,high)):
        sorted_values[a:b+1] = q[k]
        if k:
            j = high[k-1]
            w = np.arange(1,a-j)[:,None,None,None]/(a-j)
            sorted_values[j+1:a] = q[k-1]+w*(q[k]-q[k-1])
    sorted_values[high[-1]+1:] = q[-1]
    sorted_values[:,:,0] = np.floor(sorted_values[:,:,0]+.5)
    y = np.empty_like(sorted_values)
    np.put_along_axis(y,order,sorted_values,axis=0)
    np.testing.assert_array_equal(np.quantile(y,LEVELS,axis=0),q)
    return y


def margins(fixed,tree):
    q = np.moveaxis(tree,-1,0).astype(float)
    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    q[:,:,:,1] = q[:,:,:,1].clip(0,.25)
    half = (fixed['b7']+fixed['holidays'])/2
    half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
    if 'half' in fixed:
        np.testing.assert_array_equal(half,fixed['half'])
    # Availability is measured before retrospective fills. One decision per
    # issue and location shared by both targets and the entire four-week path.
    fresh = (fixed['age']==0).all(1)[None,:,None,None,:]
    return dict(half=half,half_gaps=np.where(fresh,half,q),
                holiday_gaps=np.where(fresh,fixed['holidays'],q),tree=q)


def collect(season,view,template):
    if season==SEASON:
        with np.load(benchmark('flu',view)) as f:
            fixed = dict(f)
        tree = fall_trees(fixed)
        x = reference_draws('flu',view,fixed)
    else:
        with np.load(DEST/view/f'flu-{season}.npz') as f:
            fixed = dict(f)
        tree = tree_quantiles(season,view)
        job = next(j for j in read_jobs(STUDY) if j['name']==template)
        x = draw_bank(files(job,season,view,STUDY),fixed,view,continuous=True)
    qs = margins(fixed,tree)
    if PERSISTENCE:
        qs = {'half_gaps':qs['half_gaps']}
    ids = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
    examples = {m:[] for m in qs}
    paths,rows,weeks = [],[],[]
    for i,day in enumerate(fixed['dates'][:,0]):
        # Do not break ties using the realized counts or a different order for each week.
        order = np.argsort(x[i],axis=0,kind='stable')
        window = {k:fixed[k][i:i+1] for k in ['dates','mask','truth']}
        window.update({k:fixed[k] for k in ['targets','locations']})
        for name,q in qs.items():
            y = match_quantiles(order,q[:,i])
            examples[name].append(y[ids])
            if window['mask'][0].all(0).any():
                paths.append(path_scores(y[None],window,dict(model=name,template=template)))
        if (CONFIRM or PERSISTENCE) and template==CHANGE:
            weights = {'trend':SMOOTH['trend']} if PERSISTENCE else SMOOTH
            for variant,adjusted in smooth_orders(order,weights):
                y = match_quantiles(adjusted,qs['half_gaps'][:,i])
                examples.setdefault(variant,[]).append(y[ids])
                if window['mask'][0].all(0).any():
                    paths.append(path_scores(y[None],window,dict(model='half_gaps',template=variant)))
    for name,q in qs.items():
        r,w = weekly(q,fixed,dict(model=name))
        rows.extend(r)
        weeks.extend(w)
    folder = ROOT/f'{season}-{view}-{template}'
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'examples.npz',**{m:np.stack(v) for m,v in examples.items()},member=ids,
                        **{k:fixed[k] for k in ['dates','mask','truth','locations','targets','age']})
    pd.DataFrame(rows).to_csv(folder/'weekly.csv',index=False)
    pd.concat(weeks).to_csv(folder/'issues.csv',index=False)
    pd.concat(paths).to_csv(folder/'paths.tmp.gz',index=False)
    (folder/'paths.tmp.gz').replace(folder/'paths.csv.gz')
    print(folder,len(x),'issues',len(x[0]),'members, all quantiles reproduced')


def rank():
    rows,paths,uncertainty = [],[],[]
    for season,view in dict.fromkeys((s,v) for s,v,_ in JOBS):
        meta = dict(season=season,inputs=view)
        folders = [ROOT/f'{s}-{v}-{t}' for s,v,t in JOBS if s==season and v==view]
        first = pd.read_csv(folders[0]/'weekly.csv')
        for folder in folders[1:]:
            pd.testing.assert_frame_equal(first,pd.read_csv(folder/'weekly.csv'),check_exact=True)
        rows.append(first.assign(**meta))
        weeks = pd.read_csv(folders[0]/'issues.csv')
        pairs = [('half_gaps',m) for m in ['half','holiday_gaps','tree']]
        for target,g in ([] if PERSISTENCE else weeks.groupby('target')):
            for metric in ['wis','logwis']:
                if g[metric].notna().all():
                    uncertainty.extend(compare(g,pairs,metric,**meta,target=target))
        d = pd.concat([pd.read_csv(f/'paths.csv.gz') for f in folders])
        by = d.assign(area=np.where(d.location=='US','US','states')).groupby(['target','area','model','template'])
        paths.append(by.mean(numeric_only=True).assign(n=by.size(),**meta).reset_index())
        if len(folders)>=2:
            for (target,margin),g in d[d.location!='US'].groupby(['target','model']):
                by = g.groupby(['ref','template'])
                issues = by.mean(numeric_only=True).assign(n=by.size()).reset_index().rename(columns={'template':'model'})
                pairs = [(CHANGE,CONTROL)]
                if PERSISTENCE:
                    pairs += [(k,base) for k in TEMPLATES for base in [CHANGE,'trend'] if k!=base]
                    pairs += [(k,k.replace('.mixed','.pairs')) for k in TEMPLATES
                              if k.endswith('.mixed') and k.replace('.mixed','.pairs')!=CHANGE]
                if CONFIRM and margin=='half_gaps':
                    pairs += [(k,CHANGE) for k in SMOOTH]+[('trend',k) for k in [CONTROL,'shared_trend','mean']]
                metrics = ['peak_week_rps','peak_wis','total_wis','interior_brier','reversal_brier','later_brier']
                if CONFIRM or PERSISTENCE:
                    metrics.append('large_brier')
                for metric in metrics:
                    if issues[metric].notna().all():
                        uncertainty.extend(compare(issues,pairs,metric,**meta,target=target,margin=margin))
    result = pd.concat(rows)
    result.to_csv(OUT/f'{ROOT.name}-weekly.csv',index=False)
    pd.concat(paths).to_csv(OUT/f'{ROOT.name}-paths.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/f'{ROOT.name}-uncertainty.csv',index=False)
    print(result.query("group=='states'").pivot(index=['target','season','inputs'],columns='model',values='wis').round(5))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*JOBS[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,(s,v,t) in enumerate(JOBS) if not (ROOT/f'{s}-{v}-{t}'/'paths.csv.gz').is_file()]
        print(len(JOBS),'path comparisons,',len(todo),'remaining')
        print(','.join(map(str,todo)))

"""Can the flu ED distribution use longer boosting without losing coverage in the tails?"""
from itertools import product
import os
import sys

import numpy as np
import pandas as pd

import delay_trees
import fall_trees
from blend_paths import margins, match_quantiles, smooth_orders, SMOOTH
from chromantis.experiment.planner import read_jobs
from coupling import tree_quantiles, CASES
from delay_trees import STEPS, RATES
from fall import OUT, LEVELS
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from issue_uncertainty import compare
from refit import weekly, reference_draws
from strict import reference
from trajectory import direction, files, draw_bank, metrics
from trees import VIEWS, training, load, predict, PANEL

ROOT = delay_trees.ROOT.with_name('rp16-ed-trees')
NETWORK = ROOT.with_name('rp16-flu-confirm')
JOBS = list(product(range(10),RATES))
TARGET = 'nssp_flu_proportion'
PAIRS = [('long','short'),('tails','long'),('mix','tails'),('mix','long')]
PAIRS += [(m,b) for m in ('long','tails','mix') for b in ('half','half_gaps')]
LEVEL = os.getenv('LEVEL')=='1'
DEST = ROOT.with_name('rp16-ed-level') if LEVEL else ROOT
if LEVEL:
    PAIRS = [(m,b) for m in ('shift','scale','shift_late','quarter') for b in ('half','mix')]


def prepare():
    # Two new sets of simulated histories, each including one equally weighted fit
    # and one with double weight on each of the four completed training seasons.
    ROOT.mkdir(exist_ok=True,parents=True)
    panel = load(PANEL)
    with np.load(fall_trees.ROOT/'test.npz') as test:
        for first in (0,5):
            for j,unit,data in training(panel,SEASON,fall_trees.P,seed=720+first):
                np.testing.assert_array_equal(unit,test['unit'])
                path = ROOT/f'train-{first+j}.npz'
                np.savez(path.with_suffix('.tmp.npz'),**data)
                path.with_suffix('.tmp.npz').replace(path)
            assert j==4


def fit(index):
    bag,rate = JOBS[index]
    with np.load(ROOT/f'train-{bag}.npz') as train, np.load(fall_trees.ROOT/'test.npz') as test:
        x = train['X']
        z = test['X'].reshape(-1,x.shape[1])
        q = predict(x,train['level']-train['anchor'],train['weight'],z,7,rate,720+bag,STEPS)
        anchor = test['anchor']
        q = q.reshape(len(STEPS),*anchor.shape,len(LEVELS))
        q = (q+anchor[...,None]).clip(min=0)**4 * test['unit'][...,None]
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q.astype('float32'),bag=bag,rate=rate)
        path.with_suffix('.tmp.npz').replace(path)
        print(index,bag,rate,q.shape)


def pooled(season,view):
    # Reuse completed three-season fits, including the paired earlier stopping points.
    if season==SEASON:
        assert view=='archived'
        paths = [ROOT/f'pred-{i}.npz' for i in range(len(JOBS))]
    else:
        paths = [delay_trees.ROOT/f'pred-{i}.npz' for i,(s,a,_,_) in enumerate(delay_trees.JOBS)
                 if s==season and a=='usual']
    q = 0.
    for file in paths:
        with np.load(file) as f:
            z = f['q']
            if season!=SEASON:
                z = z[:,VIEWS.index(view)]
            q = q+z.astype(float)/len(paths)
    return q[:2].mean(0),q[2:].mean(0)


def forecasts(season,view,fixed):
    base = fall_trees.tree_quantiles(fixed) if season==SEASON else tree_quantiles(season,view)
    m = margins(fixed,base)
    return combine_ed(m,pooled(season,view),fixed['age'],LEVEL)


def combine_ed(m,trees,age,adjust):
    # Hold admissions fixed for every ED comparison. Map a complete trajectory
    # to each set of quantiles with the same member identity across channels.
    def ed(z):
        return np.moveaxis(z[:,:,1],-1,0).clip(0,.25)
    early,late = map(ed,trees)
    assert np.allclose(LEVELS[[2,-3]],[.05,.95])
    # Keep late central quantiles. Widen only the outer 5% to include earlier estimates.
    tails = late.copy()
    tails[:3] = np.minimum(early[:3],late[:3])
    tails[-3:] = np.maximum(early[-3:],late[-3:])
    half = m['half'][:,:,:,1]
    options = dict(half=half,half_gaps=m['half_gaps'][:,:,:,1],short=early,long=late,
                   tails=tails,mix=(tails+half)/2)
    if adjust:
        # One adjustment per location and issue. A common offset preserves
        # differences, a common ratio preserves relative changes (before clipping).
        mix = options['mix']
        mid = list(LEVELS).index(.5)
        level = half[mid].mean(axis=1,keepdims=True)
        delta = mix[mid].mean(axis=1,keepdims=True)-level
        shift = (half+delta).clip(0,.25)
        scale = (half*(1+delta/np.maximum(level,.0005))).clip(0,.25)
        late = age[:,1,None,:]!=0
        options = dict(half=half,half_gaps=options['half_gaps'],mix=mix,shift=shift,scale=scale,
                       shift_late=np.where(late,shift,mix),quarter=(half+mix)/2)
    result = {}
    for name,values in options.items():
        q = m['half_gaps'].copy()
        q[:,:,:,1] = values
        assert np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
        result[name] = q
    return result


def template(season,view,fixed):
    if season==SEASON:
        eps = snapshots('flu')
        x = np.stack([np.where(e['available'][-5:,1],e['values'][-5:,1],np.nan) for e in eps])
        age = fixed['age'][:,1]
        history = np.where(age[:,None]==0,x[:,1:],x[:,:4])
        before = history[:,:2].mean(1)
        delta = history[:,2:].mean(1)-before
        rise = np.isin(age,[0,1]) & (delta>=np.maximum(.1*before,.0005))
        return reference_draws('flu',view,fixed),np.where(rise,delta,np.nan)
    job = next(j for j in read_jobs(NETWORK) if j['name']=='base.weekly.change2')
    bank = draw_bank(files(job,season,view,NETWORK),fixed,view,continuous=True)
    with np.load(NETWORK/'rises'/f'{season}-{view}-base'/'examples.npz') as f:
        for key in ('dates','locations','mask','age','targets'):
            np.testing.assert_array_equal(f[key],fixed[key])
        return bank,f['past'][:,1]


def score_paths(season,view,fixed,models):
    draws,past = template(season,view,fixed)
    return evaluate_paths(fixed,models,draws,past,DEST/f'{season}-{view}',season!=SEASON)


def evaluate_paths(fixed,models,draws,past,folder,smooth):
    ids = np.random.default_rng(968).choice(draws.shape[1],128,replace=False)
    examples = {m:[] for m in models}
    rows = []
    for i,ref in enumerate(fixed['dates'][:,0]):
        order = np.argsort(draws[i],axis=0,kind='stable')
        if smooth:
            _,order = next(smooth_orders(order,{'trend':SMOOTH['trend']}))
        take = fixed['mask'][i,:,1].all(0)
        y = fixed['truth'][i,:,1].T[take]
        delta = past[i,take]
        rising = np.isfinite(delta)
        for name,q in models.items():
            z = match_quantiles(order,q[:,i])
            examples[name].append(z[ids])
            if not take.any():
                continue
            v = z[:,:,1].transpose(2,0,1)[take]
            d = metrics(v,y,False)
            if rising.any():
                for k,a in direction(v[rising],y[rising],delta[rising],False).items():
                    d.loc[rising,k] = a.astype(float)
            rows.append(d.assign(ref=ref,model=name,location=fixed['locations'][take],rising=rising))
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'examples.npz',**{k:np.stack(v) for k,v in examples.items()},member=ids,
        **{k:fixed[k] for k in ('dates','locations','targets','mask','truth','age')})
    paths = pd.concat(rows,ignore_index=True)
    paths.to_csv(folder/'paths.csv.gz',index=False)
    return paths


def rank():
    summaries,paths,tests = [],[],[]
    old = pd.read_csv(OUT/'flu-delay-trees.csv')
    for season,view in [*CASES,(SEASON,'archived')]:
        meta = dict(season=season,inputs=view)
        source = benchmark('flu',view) if season==SEASON else reference('flu',season,view)
        with np.load(source) as f:
            fixed = dict(f)
        models = forecasts(season,view,fixed)
        d = score_paths(season,view,fixed,models)
        if season!=SEASON:
            # The comparison with the original tree fallback must reproduce the
            # earlier trajectory experiment, including the same observed rises.
            check = pd.read_csv(NETWORK/'rises'/f'{season}-{view}-base'/'paths.csv.gz')
            check = check[(check.model=='trend') & (check.target==TARGET)]
            actual = d[d.model=='half_gaps']
            assert list(actual.location)==list(check.location) and list(actual.rising)==list(check.rising)
            cols = ['direction_rps','peak_week_rps','peak_wis','large_brier']
            np.testing.assert_allclose(actual[cols],check[cols],atol=1e-10)
        issues = []
        if season==SEASON:
            models.update({k:fixed[k] for k in ['submitted','holidays','b7','flusight']})
        for name,q in models.items():
            rows,weeks = weekly(q,fixed,dict(**meta,model=name))
            summaries.extend(r for r in rows if r['target']==TARGET)
            issues.extend(weeks)
            if season!=SEASON and name in ('short','long'):
                check = old[(old.season==season)&(old.inputs==view)&(old.target==TARGET)&
                            (old.model==f'usual-all-{name}-tree')&(old.group=='states')]
                actual = next(r['wis'] for r in rows if r['target']==TARGET and r['group']=='states')
                np.testing.assert_allclose(actual,check.wis.item(),rtol=1e-7)
        pairs = PAIRS+([(m,'submitted') for m in models if m!='submitted'] if season==SEASON else [])
        tests.extend(compare(pd.concat(issues).query('target==@TARGET'),pairs,**meta))
        for area,g in d.groupby(np.where(d.location=='US','US','states')):
            for group,take in [('all',g),('rising',g[g.rising])]:
                if take.empty:
                    continue
                by = take.groupby('model')
                stats = by.mean(numeric_only=True).assign(n=by.size(),area=area,group=group,**meta)
                if group=='all':
                    stats.loc[:,['direction_rps','decline_prob','decline_actual','continue_prob',
                                 'continue_actual','change_wis']] = np.nan
                paths.append(stats.reset_index())
                if area!='states':
                    continue
                by = take.groupby(['ref','model'])
                means = by.mean(numeric_only=True).assign(n=by.size())
                dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
                idx = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
                d0 = means.reindex(idx,fill_value=0).reset_index()
                measures = ['direction_rps'] if group=='rising' else ['peak_week_rps','peak_wis','large_brier']
                if len(dates)>4 and take.ref.nunique()>4:
                    for metric in measures:
                        for row in compare(d0,PAIRS,metric,**meta):
                            tests.append(dict(row,issues=take.ref.nunique()))
        print(season,view,'scored',flush=True)
    scores = pd.DataFrame(summaries)
    prefix = 'flu-ed-level' if LEVEL else 'flu-ed-trees'
    scores.to_csv(OUT/f'{prefix}.csv',index=False)
    pd.concat(paths).to_csv(OUT/f'{prefix}-paths.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{prefix}-uncertainty.csv',index=False)
    print(scores[scores.group=='states'].pivot(index=['season','inputs'],columns='model',values='wis').round(5))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='fit':
        fit(int(sys.argv[2]))
    elif sys.argv[1]=='rank':
        rank()
    elif LEVEL:
        assert all((ROOT/f'pred-{i}.npz').is_file() for i in range(len(JOBS)))
        for s,v in [*CASES,(SEASON,'archived')]:
            print(s,v,'scored' if (DEST/f'{s}-{v}'/'paths.csv.gz').exists() else 'pending')
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'four-season ED tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

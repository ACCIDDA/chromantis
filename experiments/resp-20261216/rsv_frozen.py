"""RSV reporting interruptions on otherwise current archived Wednesdays.

Only four real issues had one-week delays. The primary test withholds one
release including all revisions to older weeks, retaining the prior archive.
Check two missing releases on precisely the same issues. Compare a 50% GRU
weight with the existing outage trees alone, averaging two learning rates
and two spatial contexts. Keep the eight-seed draws together across weeks.
"""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from chromantis.experiment import fit
from chromantis.experiment.planner import read_jobs
from fall import OUT, scores
from frozen_reports import freeze, replay
from issue_uncertainty import compare
from refit import path_scores, recent_rise, weekly
from resp_trees import RATES, STEPS, STUDIES, rounded
from seasons import PROBLEM, read_model
from strict import reference
from trajectory import draw_bank, files
from trees import design, predict

ROOT = Path('data/experiments/rp16-rsv-frozen')
CACHE = ROOT.with_name('rp16-resp-trees-confirm')
NET = ROOT.with_name('rp16-rsv-context')
MODELS = [f'{r}.code0.changes.{k}' for r,k in product(('base','slow'),('near','half'))]
CASES = list(product(PROBLEM.folds,range(4),RATES))+list(product(PROBLEM.folds,MODELS))
SEED = 864


def episodes(season,root,job):
    p = fit.Problem.load(root/'problem.json')
    scenario = fit.Scenario.from_string(job['scenario'])
    meta = json.loads((root/'experiment.json').read_text())
    assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
    panel = fit.load(meta['dataset'])
    c = list(panel['target_names']).index('nhsn_rsv_admissions')
    assert not np.isfinite(panel['targets'][panel['dates']<np.datetime64('2024-11-02'),:,c]).any()
    raw = fit.cv.score_episodes(panel,replace(p,evaluation_inputs='archived'),scenario,season,'rsv')
    lookup = {str(e['target_dates'][0]):e for e in fit.forecast_labels(p,scenario,raw)}
    with np.load(reference('rsv',season)) as z:
        ep = [lookup[str(t)] for t in z['dates'][:,0]]
        assert (np.diff(z['dates'][:,0]).astype(int)==7).all()
        np.testing.assert_array_equal(ep[0]['locations'],z['locations'])
        np.testing.assert_array_equal(p.targets,z['targets'])
        np.testing.assert_array_equal(np.stack([e['available'][-1] for e in ep]),z['age']==0)
        ok = (z['age'][:,0]==0).all(1)
    ix = np.flatnonzero(np.convolve(ok,np.ones(3),mode='valid')==3)+2
    assert len(ix)>20
    frozen = {k:[freeze(ep[t-k],ep[t],k) for t in ix] for k in (1,2)}
    return p,scenario,ep,ix,frozen


def prepare(season,dest=ROOT,inputs=None):
    study,name = STUDIES['rsv']
    root = ROOT.with_name(study)
    job = next(j for j in read_jobs(root) if j['name']==name)
    _,_,ep,ix,frozen = episodes(season,root,job)
    if inputs is not None:
        frozen = inputs(ep,ix,frozen)
    fold = files(job,season,'reported',root)[0].parents[1]
    with (fold/'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    with np.load(CACHE/f'rsv-{season}'/'test.npz') as saved:
        unit = saved['unit']
        X,anchor = design(corrector.apply_batch(ep),unit)
        np.testing.assert_array_equal(X,saved['archived'])
        np.testing.assert_array_equal(anchor,saved['archived_anchor'])
    # Include the original rows to verify exact recovery of the saved tree forecasts.
    features,bases = [X],[anchor]
    for eps in frozen.values():
        x,b = design(corrector.apply_batch(eps),unit)
        features.append(x)
        bases.append(b)
    dest.mkdir(exist_ok=True,parents=True)
    fn = dest/f'{season}-test.npz'
    np.savez(fn.with_suffix('.tmp.npz'),X=np.concatenate(features),anchor=np.concatenate(bases),ix=ix,unit=unit)
    fn.with_suffix('.tmp.npz').replace(fn)
    print(season,len(ix),'paired Wednesdays')


def tree(season,bag,rate,dest=ROOT):
    with np.load(CACHE/f'rsv-{season}'/f'outages-{bag}.npz') as data,np.load(dest/f'{season}-test.npz') as test:
        X = test['X']
        a = test['anchor']
        q = predict(data['X'],data['level']-data['anchor'],data['weight'],
                    X.reshape(-1,X.shape[-1]),7,rate,SEED+bag,STEPS)
        q = q.reshape(len(STEPS),*a.shape,-1)
        return dict(q=((q+a[...,None]).clip(min=0)**4*test['unit'][...,None]).astype('float32'))


def network(season,name,source=NET,dest=ROOT,inputs=None):
    job = next(j for j in read_jobs(source) if j['name']==name)
    p,scenario,ep,ix,frozen = episodes(season,source,job)
    if inputs is not None:
        frozen = inputs(ep,ix,frozen)
    with np.load(dest/f'{season}-test.npz') as f:
        np.testing.assert_array_equal(ix,f['ix'])
    with np.load(reference('rsv',season)) as z:
        fixed = {k:z[k][ix] for k in ('dates','truth','mask')}
        fixed.update(locations=z['locations'],targets=z['targets'])
    out = {}
    with TemporaryDirectory() as folder:
        for run,seed in zip(files(job,season,'reported',source),job['seeds'],strict=True):
            for key,eps in frozen.items():
                lag = key if inputs is None else 1
                replay(run.parents[1],scenario,p,season,seed,{lag:eps},Path(folder)/str(key))
            print(name,season,seed,flush=True)
        for key,eps in frozen.items():
            lag = key if inputs is None else 1
            paths = [Path(folder)/str(key)/str(lag)/str(seed)/'forecasts.npz' for seed in job['seeds']]
            out[f'q{key}'] = read_model(paths,fixed['dates'][:,0],fixed['locations'],fixed['targets'])
            draws = draw_bank(paths,fixed,'frozen',continuous=True)
            assert draws.shape[1]==4096
            out[f'order{key}'] = draws.argsort(axis=1,kind='stable').astype('uint16')
            available = np.stack([e['available'] for e in eps])
            age = np.where(available.any(1),available[:,::-1].argmax(1),-1)
            assert (age[:,0]==lag).all()
            out[f'past{key}'] = recent_rise(eps,age)
            out[f'age{key}'] = age
    return out


def trees(season,dest=ROOT):
    avg = 0.
    for rate in RATES:
        val = 0.
        for bag in range(4):
            with np.load(result(CASES.index((season,bag,rate)),dest)) as z:
                val = val+z['q'].astype(float)/4
        avg = avg+val/len(RATES)
    q = avg[:2].mean(0)
    long = avg[2:].mean(0)
    q[:,:,1,:,3:-3] = long[:,:,1,:,3:-3]
    q[:,:,1,:,:3] = np.minimum(q[:,:,1,:,:3],long[:,:,1,:,:3])
    q[:,:,1,:,-3:] = np.maximum(q[:,:,1,:,-3:],long[:,:,1,:,-3:])
    q = rounded(np.moveaxis(q,-1,0))
    with np.load(CACHE/f'rsv-{season}'/'archived-weekly.npz') as saved:
        prior = saved['outages-7']
        np.testing.assert_array_equal(q[:,:prior.shape[1]],prior)
    return np.split(q[:,prior.shape[1]:],2,axis=1)


WEIGHTS = dict(tree=0.,quarter=.25,equal=.5,mostly_gru=.75,gru=1.)


def real_delays():
    from rsv_mix import inputs
    rows = []
    for s in PROBLEM.folds:
        f,tree_q = inputs(s,'archived')
        for name in MODELS:
            with np.load(NET/'paired'/name/f'rsv-{s}-archived.npz') as z:
                for k in ('dates','targets','locations'):
                    np.testing.assert_array_equal(f[k],z[k])
                net = z['q']
            for label,w in WEIGHTS.items():
                q = rounded((1-w)*tree_q+w*net)
                for c,t in enumerate(f['targets']):
                    i,h,l = np.nonzero(f['mask'][:,:,c,:-1] & (f['age'][:,None,0,:-1]!=0))
                    d = scores(q[:,i,h,c,l].T,f['truth'][i,h,c,l],c==0)
                    rows.append(d.assign(season=s,target=t,network=name,model=label,
                                         ref=f['dates'][i,0],age=f['age'][i,0,l],h=h))
    by = pd.concat(rows).groupby(['season','target','network','model','ref','age','h'])
    return by.mean(numeric_only=True).assign(n=by.size()).reset_index()


def rank():
    real_delays().to_csv(OUT/'rsv-observed-delays.csv',index=False)
    rows,weeks,paths,tests = [],[],[],[]
    for season in PROBLEM.folds:
        with np.load(ROOT/f'{season}-test.npz') as z:
            ix = z['ix']
        with np.load(reference('rsv',season)) as z:
            f = {k:z[k][ix] for k in ('truth','mask','dates')}
            f.update(targets=z['targets'],locations=z['locations'])
        for lag,tree_q in enumerate(trees(season),1):
            for name in MODELS:
                with np.load(result(CASES.index((season,name)))) as z:
                    f.update(age=z[f'age{lag}'],past=z[f'past{lag}'])
                    net,order = z[f'q{lag}'],z[f'order{lag}']
                for label,w in WEIGHTS.items():
                    info = dict(season=season,lag=lag,network=name,model=label)
                    q = rounded((1-w)*tree_q+w*net)
                    r,b = weekly(q,f,info)
                    rows.extend(r)
                    weeks.extend(b)
                    if label not in ('tree','equal','gru'):
                        continue
                    x = np.stack([match_quantiles(order[i],q[:,i]) for i in range(len(ix))])
                    d = path_scores(x,f,info)
                    paths.append(d[d.location!='US'])
                    del x
    pd.DataFrame(rows).to_csv(OUT/'rsv-frozen-weekly.csv',index=False)
    data = pd.concat(paths)
    keys = ['season','lag','target','network','model']
    by = data.groupby(keys)
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'rsv-frozen-paths.csv')
    for (s,lag,t),d in pd.concat(weeks).groupby(keys[:3]):
        by = d.groupby(['ref','model'])
        assert by.size().eq(len(MODELS)).all() and by.n.nunique().eq(1).all()
        dates = pd.date_range(d.ref.min(),d.ref.max(),freq='7D')
        idx = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
        means = by[['n','wis','logwis']].mean().reindex(idx,fill_value=0).reset_index()
        for metric in ('wis','logwis'):
            if means[metric].notna().all():
                for row in compare(means,[(k,'tree') for k in d.model.unique() if k!='tree'],metric,
                                   season=s,lag=lag,target=t):
                    tests.append(dict(row,issues=d.ref.nunique()))
    pd.DataFrame(tests).to_csv(OUT/'rsv-frozen-uncertainty.csv',index=False)


def result(i,dest=ROOT):
    return dest/f'pred-{i}.npz'


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare(PROBLEM.folds[int(sys.argv[2])])
    elif action=='fit':
        i = int(sys.argv[2])
        case = CASES[i]
        fn = result(i)
        data = tree(*case) if len(case)==3 else network(*case)
        np.savez(fn.with_suffix('.tmp.npz'),**data)
        fn.with_suffix('.tmp.npz').replace(fn)
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(CASES)) if not result(i).exists()]
        print(len(CASES),'RSV replay tasks,',len(todo),'remaining')
        print(','.join(map(str,todo)))

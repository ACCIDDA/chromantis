"""Pooled flu quantile trees on the same folds, Wednesday inputs and labels as the neural network."""
from dataclasses import replace
from datetime import date, timedelta
from itertools import product
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from chromantis.dataset import cv
from chromantis.dataset.build import load
from chromantis.dataset.reporting_error import ReportingErrors
from chromantis.experiment.fit import forecast_labels
from chromantis.experiment.planner import seed_state
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from fall import LEVELS, OUT, scores
from paths import nearest
from seasons import CACHE, read_model, sources
from strict import replay_path

ROOT = Path('data/experiments/rp16-trees')
FLU = ROOT.with_name('rp16-flu')
P = Problem.load('problems/us-flu-short-term-coverage.json')
PANEL = Path('data/processed/panel-coverage.npz')
S = Scenario.from_string(json.loads((Path(__file__).parent/'rp16-flu.json').read_text())['candidates']['holiday.base.equal'])
VIEWS = ('reported','archived')
BAGS = range(4)
GRID = list(product(['change','level'], [7,23], [.04,.10]))
STEPS = [60,140,260]
JOBS = list(product(P.folds,BAGS,range(len(GRID))))


def calendar_features(days):
    result = []
    for day in days:
        d = date.fromisoformat(str(day))
        year = d.year - int(d.month<7)
        first = date(year,11,1)
        thanksgiving = first + timedelta(days=(3-first.weekday())%7+21)
        angle = 2*np.pi*d.timetuple().tm_yday/365.25
        result.append([np.cos(angle),np.sin(angle),*[
            np.clip((d-holiday).days,-35,35) for holiday in
            (thanksgiving,date(year,12,25),date(year+1,1,1))]])
    return np.array(result)


def design(eps, unit):
    # One row per issue, horizon, target and location. Only historical values
    # and deterministic calendar features enter the predictors.
    locs = np.array(eps[0]['locations'])
    state = locs!='US'
    near = np.flatnonzero(state)[nearest(locs[state])]
    valid = np.stack([e['available'] for e in eps])
    v = np.stack([e['values'] for e in eps])
    x = np.where(valid,(v.clip(min=0)/unit)**.25,np.nan)
    age = np.where(valid.any(1),valid[:,::-1].argmax(1),x.shape[1])
    last = np.take_along_axis(x,(x.shape[1]-1-age.clip(max=x.shape[1]-1))[:,None],axis=1)[:,0]
    anchor = np.nan_to_num(last)
    growth = x[:,-1]-x[:,-3]
    neighbors = []
    for value in [last,growth]:
        local = value[:,:,near]
        n = np.isfinite(local).sum(-1)
        avg = np.nansum(local,axis=-1)/n.clip(min=1)
        z = np.full_like(value,np.nan)
        z[:,:,state] = np.where(n>0,avg,np.nan)
        neighbors.extend([z,value[:,:,~state]])
    prev = np.nan_to_num(x,nan=-1.)
    peak = prev.max(1)
    shape = [last,age,valid.sum(1),*x[:,-6:].transpose(1,0,2,3),
             last-x[:,-2],growth,last-x[:,-5],growth-x[:,-3]+x[:,-5],
             peak,peak-last,prev[:,::-1].argmax(1),last[:,::-1],growth[:,::-1],age[:,::-1],
             *neighbors, np.arange(2)[:,None],np.log(unit)]
    target = np.array([e['target_dates'] for e in eps])
    context = [e['context_dates'][-1] for e in eps]
    assert np.array_equal(target.astype('datetime64[D]'),np.array(context,dtype='datetime64[D]')[:,None]+7*np.arange(1,5))
    shape.extend(calendar_features(context).T[:,:,None,None])
    fields = [a[:,None] for a in np.broadcast_arrays(*shape)]
    fields.extend(calendar_features(target.ravel()).reshape(len(eps),4,-1).transpose(2,0,1)[:,:,:,None,None])
    fields.append(np.arange(4)[None,:,None,None])
    X = np.stack(np.broadcast_arrays(*fields),axis=-1).astype('float32')
    assert X.shape[:-1]==(len(eps),4,2,len(locs)) and not np.isinf(X).any()
    return X, np.broadcast_to(anchor[:,None],X.shape[:-1])


def training(panel,season,problem=P,*,seed=552,ed_delay=False,scenario=S,outages=False,
             corrector=None,admission_factor=1.):
    full = cv.fold(panel,problem,scenario,season)
    keep = np.isin(cv.week_roles(panel['dates'],problem,scenario,season),['fit','validation'])
    allowed = set(panel['dates'][keep].astype(str))
    indices = [list(panel['target_names']).index(t) for t in problem.targets]
    unit = np.nanquantile(panel['targets'][keep][:,:,indices],.95,axis=0).T
    unit = np.maximum(unit,np.array([1.,.001])[:,None])
    assert np.isfinite(unit).all()
    bank = ReportingErrors(panel,problem,scenario,season,keep)
    train = forecast_labels(problem,scenario,full.train)
    folds = cv.training_seasons(problem,scenario,season)
    labels = np.stack([e['target_values'] for e in train])
    mask = np.stack([e['target_available'] for e in train]).astype(bool)
    for e in train:
        assert all(d in allowed for d,ok in zip(e['target_dates'],e['target_available']) if ok.any())
        assert all(d in allowed for d,ok in zip(e['context_dates'],e['available']) if ok.any())
    years = np.array([folds.index(cv.season(e['context_dates'][-1])) for e in train])
    for bag in range(len(folds)+1):
        simulated = bank.batch(train,np.random.default_rng(seed+bag))
        if ed_delay:
            assert list(problem.targets)==['nhsn_flu_admissions','nssp_flu_proportion']
            hide = np.random.default_rng(seed+bag+740000).random(len(simulated)) < (1. if ed_delay=='all' else .5)
            for i in np.flatnonzero(hide):
                report = simulated[i]['available'].copy()
                report[-1,1,:] = False
                simulated[i] = dict(simulated[i],available=report)
        if outages:
            # Same preliminary values, labels and weights. In one quarter of episodes
            # hide one to six weeks or all history nationally, with equal probability.
            rng = np.random.default_rng(seed+bag+730000)
            lengths = rng.integers(1,13,len(simulated))
            for i in np.flatnonzero(rng.random(len(simulated))<.25):
                report = simulated[i]['available'].copy()
                report[-(lengths[i] if lengths[i]<=6 else len(report)):] = False
                simulated[i] = dict(simulated[i],available=report)
        if corrector is not None:
            simulated = corrector.apply_batch(simulated)
        outcomes = labels
        if admission_factor!=1.:
            assert problem.target_units==('count','proportion') and 0<admission_factor<1
            factor = np.array([admission_factor,1.],dtype=np.float32)[:,None]
            simulated = [dict(e,values=e['values']*factor) for e in simulated]
            outcomes = labels*factor
        X,base = design(simulated,unit)
        # Include one equally weighted fit and one double-weight fit per training season.
        w = np.broadcast_to((1.+(years==bag-1))[:,None,None,None],mask.shape)[mask]
        yield bag,unit,dict(X=X[mask],anchor=base[mask],level=((outcomes/unit)**.25)[mask],weight=w/w.mean())


def prepare(season):
    ROOT.mkdir(parents=True,exist_ok=True)
    panel = load(PANEL)
    attempt,_,done = seed_state(FLU,S.scenario_string,416)
    assert done
    source = attempt/f'eval_{season}'
    meta = json.loads((source/'manifest.json').read_text())
    assert meta['held_out_season']==season and meta['dataset_sha256']==sha256(PANEL)
    assert meta['scenario']==S.scenario_string and meta['fold']['training_seasons']==list(cv.training_seasons(P,S,season))
    with (source/'nowcaster.pkl').open('rb') as f:
        corrector = pickle.load(f)
    for bag,unit,data in training(panel,season):
        np.savez(ROOT/f'{season}-train-{bag}.npz',**data)
        print(season,bag,data['X'].shape,flush=True)
    test = dict(unit=unit)
    with np.load(CACHE/f'flu-{season}.npz') as fixed:
        for key in ('dates','targets','locations','mask','truth','age'):
            test[key] = fixed[key]
        np.testing.assert_array_equal(test['targets'],P.targets)
        test['reported_reference'] = fixed['holidays']
    files = sources('holidays',season)
    strict = [replay_path(f.parents[2])/f.relative_to(f.parents[2]) for f in files]
    test['archived_reference'] = read_model(strict,test['dates'][:,0],test['locations'],test['targets'])
    for view in VIEWS:
        eps = cv.score_episodes(panel,replace(P,evaluation_inputs=view),S,season,'flusight')
        by_day = {np.datetime64(e['target_dates'][0],'D'):e for e in forecast_labels(P,S,eps)}
        eps = [by_day[t] for t in test['dates'][:,0]]
        np.testing.assert_array_equal(eps[0]['locations'],test['locations'])
        np.testing.assert_array_equal(np.array([e['target_dates'] for e in eps],dtype='datetime64[D]'),test['dates'])
        m = test['mask']
        np.testing.assert_array_equal(np.stack([e['target_values'] for e in eps])[m],test['truth'][m])
        assert np.stack([e['target_available'] for e in eps])[m].all()
        if view=='archived':
            assert not any(e['filled'].any() for e in eps)
        test[view],test[view+'_anchor'] = design(corrector.apply_batch(eps),unit)
    np.savez(ROOT/f'{season}-test.npz',**test)


def predict(X,y,w,Z,leaves,lr,seed,steps=STEPS,*,min_leaf=100):
    predictions = []
    for q in LEVELS:
        tree = HistGradientBoostingRegressor(loss='quantile',quantile=float(q),learning_rate=lr,
            max_leaf_nodes=leaves,min_samples_leaf=min_leaf,max_iter=max(steps),early_stopping=False,
            random_state=seed).fit(X,y,sample_weight=w)
        predictions.append(np.stack([v for i,v in enumerate(tree.staged_predict(Z),1) if i in steps]))
    # Rearrange crossing quantiles before inversion.
    return np.sort(np.stack(predictions,axis=-1),axis=-1)


def fit(index,extra=None,destination=ROOT):
    season,bag,j = JOBS[index]
    label,leaves,lr = GRID[j]
    with np.load(ROOT/f'{season}-train-{bag}.npz') as t, np.load(ROOT/f'{season}-test.npz') as test:
        delta = label=='change'
        X = t['X']
        y = t['level'] - delta*t['anchor']
        Z = np.stack([test[v] for v in VIEWS])
        base = np.stack([test[v+'_anchor'] for v in VIEWS])
        if extra is not None:
            assert destination!=ROOT
            train_lab,test_lab = extra
            X = np.concatenate([X,train_lab],axis=-1)
            Z = np.concatenate([Z,np.broadcast_to(test_lab,(*base.shape,train_lab.shape[-1]))],axis=-1)
        q = predict(X,y,t['weight'],Z.reshape(-1,X.shape[1]),leaves,lr,552+bag)
        q = q.reshape(len(STEPS),*base.shape,len(LEVELS))
        q = (q + delta*base[...,None]).clip(min=0)**4 * test['unit'][...,None]
        assert np.isfinite(q).all()
        destination.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(destination/f'pred-{index}.npz',q=q.astype('float32'))
        print(index,season,bag,GRID[j],q.shape,flush=True)


def rank():
    rows = []
    for season in P.folds:
        with np.load(ROOT/f'{season}-test.npz') as f:
            models = {'holiday':np.stack([np.moveaxis(f[v+'_reference'],0,-1) for v in VIEWS])}
            for j,(label,leaves,lr) in enumerate(GRID):
                q = 0.
                for bag in BAGS:
                    with np.load(ROOT/f'pred-{JOBS.index((season,bag,j))}.npz') as pred:
                        q = q + pred['q'].astype(float)/len(BAGS)
                q[:,:,:,:,0] = np.floor(q[:,:,:,:,0]+.5)
                q[:,:,:,:,1] = q[:,:,:,:,1].clip(0,.25)
                for step,z in zip(STEPS,q):
                    models[f'{label}-{leaves}-{lr}-{step}'] = z
            for c,signal in enumerate(f['targets']):
                mask = f['mask'][:,:,c]
                y = f['truth'][:,:,c][mask]
                i,h,l = np.nonzero(mask)
                state = f['locations'][l]!='US'
                age = f['age'][i,c,l]
                groups = dict(all=state,later=state&(h>=2),fresh=state&(age==0),stale=state&(age>0),
                              absent=state&(age<0),US=~state)
                groups.update({f'h{k}':state&(h==k) for k in range(4)})
                for name,q in models.items():
                    for v,view in enumerate(VIEWS):
                        stat = scores(q[v,:,:,c][mask],y,c==0)
                        for group,take in groups.items():
                            if take.any():
                                rows.append(dict(season=season,inputs=view,target=signal,model=name,group=group,
                                                 n=take.sum(),**stat[take].mean().to_dict()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'flu-trees.csv',index=False)
    a = df[(df.inputs=='archived') & (df.group=='all')]
    print(a.pivot(index='model',columns=['target','season'],values='wis').round(5).to_string())


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare(P.folds[int(sys.argv[2])])
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'pooled tree fits across two seasons,',len(todo),'remaining')
        print(','.join(map(str,todo)))

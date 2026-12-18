"""Confirm the scaled admission tree blend on fresh simulations, then replay fall.

Primary comparison is equal quantile weights on the six neural forecasts
(as one ensemble) and the regular scaled change trees against that ensemble
alone. Use current admission issues for each test season, including the
holiday-adjusted fall replay. Score gaps separately. Freeze the existing
ED forecast in the primary trajectory comparison.
"""
from itertools import product
import json
import pickle
import sys

import numpy as np
import pandas as pd

import count_noise
import covid_ed
import hub_weeks
import trees
from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from covid_scale import P, RATES, SOURCE, training_rows
from fall import LEVELS, OUT
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from issue_uncertainty import compare
from refit import path_scores, recent_rise, reference_draws, weekly
from resp_trees import STEPS, STUDIES, bags, rounded, views
from strict import reference
from trajectory import draw_bank, files

ROOT = SOURCE.with_name('rp16-covid-scale-confirm')
SEED = 944
SEASONS = [*P.folds,SEASON]
ARMS = [(gap,adjust,size) for gap in ('regular','gaps') for adjust,size in
        [('raw','original'),('adjusted','original'),('adjusted','smaller')]]
JOBS = [(s,b,r,a) for s in SEASONS for b,r,a in product(bags(s),RATES,ARMS)]


def prepare(season):
    folder = ROOT/season
    folder.mkdir(parents=True,exist_ok=True)
    p = trees.Problem.load('problems/us-covid-production-coverage.json') if season==SEASON else P
    panel = trees.load(p.panel)
    study,name = STUDIES['covid']
    prior = ROOT.with_name(study)
    job = next(j for j in read_jobs(prior) if j['name']==name)
    scenario = trees.Scenario.from_string(job['scenario'])
    with np.load(SOURCE/f'covid-{season}'/'test.npz') as f:
        test = dict(f)
    if season==SEASON:
        from chromantis.experiment.fit import fit_corrector
        years = list(trees.cv.training_seasons(p,scenario,season))
        assert years==list(P.training_folds) and scenario.corrector_examples=='synthetic'
        keep = np.isin(trees.cv.week_roles(panel['dates'],p,scenario,season),['fit','validation'])
        bank = trees.ReportingErrors(panel,p,scenario,season,keep)
        train = trees.cv.fold(panel,p,scenario,season,inputs='scheduled_final').train
        # Reconstruct the identical reporting adjustment used to generate test.npz.
        corrector = fit_corrector(train,bank,p,scenario,864)
        for view in views(season):
            x,a = trees.design(corrector.apply_batch(snapshots('covid',view)),test['unit'])
            np.testing.assert_array_equal(x,test[view])
            np.testing.assert_array_equal(a,test[view+'_anchor'])
    else:
        run,_,done = trees.seed_state(prior,job['scenario'],job['seeds'][0])
        fold = run/f'eval_{season}'
        meta = json.loads((fold/'manifest.json').read_text())
        assert done and meta['dataset_sha256']==trees.sha256(p.panel)
        assert meta['held_out_season']==season and meta['scenario']==scenario.scenario_string
        assert set(meta['fold']['training_seasons'])==set(P.training_folds)-{season}
        with (fold/'nowcaster.pkl').open('rb') as f:
            corrector = pickle.load(f)
    training_rows(folder,panel,season,p,scenario,corrector,SEED,ARMS,test)
    np.savez(folder/'test.tmp.npz',**test)
    (folder/'test.tmp.npz').replace(folder/'test.npz')


def fit(index):
    s,b,r,arm = JOBS[index]
    folder = ROOT/s
    with np.load(folder/('-'.join(arm)+f'-{b}.npz')) as d,np.load(folder/'test.npz') as test:
        x = np.stack([test[v] for v in views(s)])
        a = np.stack([test[v+'_anchor'] for v in views(s)])
        q = trees.predict(d['X'],d['level']-d['anchor'],d['weight'],x.reshape(-1,x.shape[-1]),
                          7,r,SEED+b,STEPS,min_leaf=300 if arm[2]=='smaller' else 100)
        q = q.reshape(len(STEPS),*a.shape,len(LEVELS))
        q = ((q+a[...,None]).clip(min=0)**4*test['unit'][...,None]).astype('float32')
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q)
        path.with_suffix('.tmp.npz').replace(path)
        print(index,s,b,r,arm,q.shape)


def ensembles(s):
    result = {}
    for arm in ARMS:
        q = 0.
        for b,r in product(bags(s),RATES):
            i = JOBS.index((s,b,r,arm))
            with np.load(ROOT/f'pred-{i}.npz') as f:
                q = q+f['q'].astype(float)/(len(bags(s))*len(RATES))
        short = q[:2].mean(0)
        ed = q[2:,:,:,:,1].mean(0)
        ed[...,:3] = np.minimum(ed[...,:3],short[:,:,:,1,:,:3])
        ed[...,-3:] = np.maximum(ed[...,-3:],short[:,:,:,1,:,-3:])
        short[:,:,:,1] = ed
        result['-'.join(arm)] = np.moveaxis(short,-1,1)
    return result


def combine(fixed,prior,trees_):
    parent,half = prior['parent'],prior['half']
    np.testing.assert_array_equal(parent,fixed['covid'])
    staged = covid_ed.weekly_models(fixed,prior)['later_equal'].swapaxes(0,1)
    models = dict(parent=parent,half=half,previous=parent.copy(),**trees_)
    models['previous'][:,:,:,1] = staged
    for name,q in trees_.items():
        z = rounded((q+parent)/2)
        z[:,:,:,1] = staged
        models[name+'+parent'] = z
    # Evaluate the ED schedule without changing a single admission quantile.
    base = models['regular-adjusted-smaller+parent']
    for suffix in ('raw-original','adjusted-original','adjusted-smaller'):
        q = dict(half=half,**{'change-7':trees_['regular-'+suffix],'outages-7':trees_['gaps-'+suffix]})
        ed = covid_ed.weekly_models(fixed,q)['later_equal']
        z = base.copy()
        z[:,:,:,1] = ed.swapaxes(0,1)
        models['ed-'+suffix] = z
    if 'submitted' in fixed:
        models['submitted'] = fixed['submitted']
    return models


def trajectories(s,view,fixed,models):
    if s==SEASON:
        bank = reference_draws('covid',view,fixed)
    else:
        prior = ROOT.with_name('rp16-covid-turns')
        job = next(j for j in read_jobs(prior) if j['name']=='growth.base.paths.usual')
        bank = draw_bank(files(job,s,view,prior),fixed,view,continuous=True)
    ids = np.random.default_rng(968).choice(bank.shape[1],128,replace=False)
    saved = {k:[] for k in ('previous','regular-adjusted-original+parent','regular-adjusted-smaller+parent',
                             'gaps-adjusted-smaller+parent','ed-adjusted-smaller')}
    rows = []
    for i,day in enumerate(fixed['dates'][:,0]):
        order = bank[i].argsort(axis=0,kind='stable')
        window = {k:fixed[k][i:i+1] for k in ('dates','truth','mask','past')}
        window.update({k:fixed[k] for k in ('locations','targets')})
        for k in saved:
            x = match_quantiles(order,models[k][:,i])
            z = dict(count_noise.perturb(x,day))['random_trend']
            np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=0),models[k][:,i])
            saved[k].append(z[ids])
            if window['mask'][0].all(0).any():
                scores = path_scores(z[None],window,dict(season=s,inputs=view,model=k))
                age = pd.Series(fixed['age'][i,0],index=fixed['locations'])
                rows.append(scores.assign(current=scores.location.map(age)==0))
    np.savez_compressed(ROOT/s/f'{view}-paths.npz',member=ids,**{k:np.stack(v) for k,v in saved.items()},
        **{k:fixed[k] for k in ('locations','targets','age','mask','truth','dates','past')})
    return pd.concat(rows,ignore_index=True)


def rank():
    rows,issues,tests,paths = [],[],[],[]
    for s in SEASONS:
        pooled = ensembles(s)
        for j,v in enumerate(views(s)):
            path = benchmark('covid',v) if s==SEASON else reference('covid',s,v)
            with np.load(path) as f,np.load(ROOT/s/'test.npz') as t:
                fixed = dict(f)
                np.testing.assert_array_equal(fixed['dates'],t['dates'])
                fixed['past'] = recent_rise(snapshots('covid',v),fixed['age']) if s==SEASON else t['past']
            with np.load(SOURCE/f'covid-{s}'/f'{v}-weekly.npz') as prior:
                models = combine(fixed,prior,{k:rounded(q[j]) for k,q in pooled.items()})
            np.savez_compressed(ROOT/s/f'{v}-weekly.npz',**models)
            current = fixed['age'][:,0]==0
            for label,take in [('all',np.ones_like(current)),('current',current),
                               ('rise',current&np.isfinite(fixed['past'][:,0]))]:
                subset = dict(fixed,mask=fixed['mask']&take[:,None,None])
                if not subset['mask'][:,:,:,:-1].any():
                    continue
                for k,q in models.items():
                    stat,by_ref = weekly(q,subset,dict(model=k,season=s,inputs=v,period=label))
                    rows.extend(stat)
                    issues.extend(by_ref)
            if v!='reported':
                paths.append(trajectories(s,v,fixed,models))
            print(s,v,'done',flush=True)
    d = pd.concat(issues)
    d.to_csv(ROOT/'issues.csv.gz',index=False)
    for (s,v,t,p),g in d.groupby(['season','inputs','target','period']):
        if g.ref.nunique()<5:
            continue
        names = sorted(g.model.unique())
        ix = pd.MultiIndex.from_product([pd.date_range(g.ref.min(),g.ref.max(),freq='7D'),names],names=['ref','model'])
        full = g.set_index(['ref','model'])[['wis','logwis','n']].reindex(ix,fill_value=0).reset_index()
        pairs = [(k,b) for k in names for b in ('parent','previous','half','submitted','regular-adjusted-original+parent')
                 if b in names and k!=b]
        for metric in ('wis','logwis'):
            if g[metric].notna().all():
                tests.extend(compare(full,pairs,metric,season=s,inputs=v,target=t,period=p))
    h = d[(d.period=='all')&(d.season!=SEASON)].copy()
    h['ref'] = h.ref.astype(str)
    hub_weeks.summarize(h).to_csv(OUT/'covid-scale-confirm-hub.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'covid-scale-confirm-uncertainty.csv',index=False)
    data = pd.concat(paths)
    data.to_csv(ROOT/'paths.csv.gz',index=False)
    by = data.assign(area=np.where(data.location=='US','US','states')).groupby(
        ['season','inputs','model','area','target','current'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'covid-scale-confirm-paths.csv')
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'covid-scale-confirm-weekly.csv',index=False)
    print(result.query("period=='current' and group=='states' and inputs!='reported'").pivot(
        index='model',columns=['season','inputs','target'],values='wis').round(4).to_string())


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare(SEASONS[int(sys.argv[2])])
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'COVID tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

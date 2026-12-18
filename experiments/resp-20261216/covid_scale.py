"""Does augmenting COVID waves at lower admission levels prevent low-season overshoot?

Primary test is equal weight on 1, 1/2 and 1/4 of each training admission
history and its revised labels, leaving ED unchanged. Use seven-leaf trees
on changes without masked outages. Evaluate archived current reports against
the same unscaled fitting rows. Check outage masking separately. Cross the
recent-report correction in training with and without the same correction
at evaluation. Neither the held-out observations nor their scale enter fitting.
"""
from dataclasses import replace
from itertools import product
import json
import pickle
import sys

import numpy as np
import pandas as pd

import count_noise
import trees
from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, OUT
from issue_uncertainty import compare
from refit import weekly
from resp_trees import STUDIES, rounded
from strict import reference
from trajectory import direction, draw_bank, files, metrics

ROOT = trees.ROOT.with_name('rp16-covid-scale')
SOURCE = ROOT.with_name('rp16-resp-trees-confirm')
P = trees.Problem.load('problems/us-covid-short-term-coverage.json')
SEED = 912
RATES = (.04,.10)
STEPS = (140,260,520)
ARMS = list(product(['regular','gaps'],['raw','adjusted'],['original','smaller']))
JOBS = list(product(P.folds,trees.BAGS,RATES,ARMS))


def prepare(season):
    folder = ROOT/season
    folder.mkdir(parents=True,exist_ok=True)
    panel = trees.load(P.panel)
    study,name = STUDIES['covid']
    prior = ROOT.with_name(study)
    job = next(j for j in read_jobs(prior) if j['name']==name)
    scenario = trees.Scenario.from_string(job['scenario'])
    run,_,done = trees.seed_state(prior,job['scenario'],job['seeds'][0])
    fold = run/f'eval_{season}'
    meta = json.loads((fold/'manifest.json').read_text())
    assert done and meta['dataset_sha256']==trees.sha256(P.panel)
    assert meta['held_out_season']==season and meta['scenario']==scenario.scenario_string
    assert set(meta['fold']['training_seasons'])==set(P.training_folds)-{season}
    with (fold/'nowcaster.pkl').open('rb') as f:
        corrector = pickle.load(f)
    with np.load(SOURCE/f'covid-{season}'/'test.npz') as f:
        test = dict(f)
    for view in trees.VIEWS:
        raw = trees.cv.score_episodes(panel,replace(P,evaluation_inputs=view),scenario,season,'covid')
        by_day = {np.datetime64(e['target_dates'][0]):e for e in trees.forecast_labels(P,scenario,raw)}
        eps = [by_day[t] for t in test['dates'][:,0]]
        if view=='archived':
            assert not any(e['filled'].any() for e in eps)
        test[view+'_raw'],test[view+'_raw_anchor'] = trees.design(eps,test['unit'])
        x,a = trees.design(corrector.apply_batch(eps),test['unit'])
        np.testing.assert_array_equal(x,test[view])
        np.testing.assert_array_equal(a,test[view+'_anchor'])
    training_rows(folder,panel,season,P,scenario,corrector,SEED,ARMS,test)
    np.savez(folder/'test.tmp.npz',**test)
    (folder/'test.tmp.npz').replace(folder/'test.npz')


def training_rows(folder,panel,season,problem,scenario,corrector,seed,arms,test):
    # Each copy reuses the same preliminary-report draw and missingness pattern.
    for gaps,adjust in sorted({(g,a) for g,a,_ in arms}):
        factors = (1.,.5,.25) if (gaps,adjust,'smaller') in arms else (1.,)
        streams = [trees.training(panel,season,problem,seed=seed,scenario=scenario,outages=gaps=='gaps',
                   corrector=corrector if adjust=='adjusted' else None,admission_factor=f) for f in factors]
        for b,group in enumerate(zip(*streams,strict=True)):
            base = group[0][2]
            count = base['X'][:,23]==0
            assert count.any() and (~count).any()
            for factor,(bag,unit,d) in zip(factors,group,strict=True):
                assert bag==b
                np.testing.assert_array_equal(unit,test['unit'])
                np.testing.assert_array_equal(d['weight'],base['weight'])
                np.testing.assert_array_equal(np.isnan(d['X']),np.isnan(base['X']))
                for key in ('anchor','level'):
                    np.testing.assert_allclose(d[key],base[key]*np.where(count,factor**.25,1.),rtol=1e-5)
            for size,n in [('original',1),('smaller',3)]:
                if (gaps,adjust,size) not in arms:
                    continue
                data = {k:np.concatenate([d[k] for _,_,d in group[:n]]) for k in base}
                data['weight'] /= n
                np.testing.assert_allclose(data['weight'].sum(),base['weight'].sum())
                np.savez(folder/f'{gaps}-{adjust}-{size}-{b}.npz',**data)
        assert b==len(problem.training_folds)-(season in problem.training_folds)


def fit(index):
    season,bag,rate,arm = JOBS[index]
    folder = ROOT/season
    with np.load(folder/('-'.join(arm)+f'-{bag}.npz')) as data,np.load(folder/'test.npz') as test:
        inputs = [v+suffix for v in trees.VIEWS for suffix in ('','_raw')]
        x = np.stack([test[v] for v in inputs])
        a = np.stack([test[v+'_anchor'] for v in inputs])
        q = trees.predict(data['X'],data['level']-data['anchor'],data['weight'],x.reshape(-1,x.shape[-1]),
                          7,rate,SEED+bag,STEPS,min_leaf=300 if arm[2]=='smaller' else 100)
        q = q.reshape(len(STEPS),*a.shape,len(LEVELS))
        q = ((q+a[...,None]).clip(min=0)**4*test['unit'][...,None]).astype('float32')
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q)
        path.with_suffix('.tmp.npz').replace(path)
        print(index,season,bag,rate,arm,q.shape)


def trajectories(season,fixed,models,current,past):
    # A common template and the same member innovations isolate weekly forecasts.
    study,name = STUDIES['covid']
    prior = ROOT.with_name(study)
    job = next(j for j in read_jobs(prior) if j['name']==name)
    bank = draw_bank(files(job,season,'archived',prior),fixed,'archived',continuous=True)
    assert bank.shape[1]==4096 and fixed['locations'][-1]=='US'
    rows = []
    for i,day in enumerate(fixed['dates'][:,0]):
        take = current[i] & fixed['mask'][i,:,0].all(0) & (fixed['locations']!='US')
        if not take.any():
            continue
        y = fixed['truth'][i,:,0].T[take]
        v = past[i,0,take]
        rise = np.isfinite(v)
        order = bank[i].argsort(axis=0,kind='stable')
        for label,q in models.items():
            if label not in ('parent','half','outages-7','trend-0.5') and not label.endswith('-adjusted'):
                continue
            z = match_quantiles(order,q[:,i])
            draws = dict(count_noise.perturb(z,day))['random_trend']
            np.testing.assert_array_equal(np.quantile(draws,LEVELS,axis=0),q[:,i])
            x = draws[:,:,0].transpose(2,0,1)[take]
            stats = metrics(x,y,True).assign(**count_noise.movement(x,y,True))
            if rise.any():
                for col,val in direction(x[rise],y[rise],v[rise],True).items():
                    stats.loc[rise,col] = val.astype(float)
            rows.append(stats.assign(ref=day,model=label,location=fixed['locations'][take],rising=rise,season=season))
    return pd.concat(rows,ignore_index=True)


def rank():
    rows,tests,replicates,paths = [],[],[],[]
    for season in P.folds:
        folder = ROOT/season
        with np.load(folder/'test.npz') as f:
            test = dict(f)
        for j,view in enumerate(trees.VIEWS):
            with np.load(reference('covid',season,view)) as f:
                fixed = dict(f)
            np.testing.assert_array_equal(fixed['dates'],test['dates'])
            with np.load(SOURCE/f'covid-{season}'/f'{view}-weekly.npz') as f:
                models = {k:f[k] for k in ('parent','half','change-7','outages-7','trend-0.5')}
            np.testing.assert_array_equal(models['parent'],fixed['covid'])
            current = fixed['age'][:,0]==0
            # Use only the uncorrected archive to define a low starting level in either replay.
            low = current & (test['archived_raw_anchor'][:,0,0]**4 < .25)
            groups = dict(all=np.ones_like(current),current=current,low=low,higher=current&~low,
                          summer=current&np.isin(pd.DatetimeIndex(fixed['dates'][:,0]).month,[6,7,8,9])[:,None],
                          rising=current&np.isfinite(test['past'][:,0]))
            pairs = []
            for arm in ARMS:
                avg = 0.
                for bag,rate in product(trees.BAGS,RATES):
                    i = JOBS.index((season,bag,rate,arm))
                    with np.load(ROOT/f'pred-{i}.npz') as f:
                        q = f['q'][:,2*j:2*j+2].astype(float)
                    avg = avg+q/8
                    for step,z in zip(STEPS,q):
                        # Compare fitting weights and stopping budgets on the original corrected inputs.
                        ix = fixed['mask'][:,:,0] & current[:,None] & (fixed['locations']!='US')
                        pred = rounded(np.moveaxis(z[0],-1,0))[:,:,:,0]
                        loss = trees.scores(pred[:,ix].T,fixed['truth'][:,:,0][ix],True)
                        replicates.append(dict(season=season,view=view,model='-'.join(arm),bag=bag,
                            rate=rate,step=step,wis=loss.wis.mean(),logwis=loss.logwis.mean(),n=len(loss)))
                for k,inputs in enumerate(('adjusted','raw')):
                    name = '-'.join((*arm,inputs))
                    models[name] = rounded(np.moveaxis(avg[:2,k].mean(0),-1,0))
                    for base in ['parent','-'.join((arm[0],'raw','original','adjusted')),
                                 '-'.join((*arm[:2],'original',inputs))]:
                        if name!=base and (name,base) not in pairs:
                            pairs.append((name,base))
            np.savez_compressed(folder/f'{view}-weekly.npz',**models)
            if view=='archived':
                paths.append(trajectories(season,fixed,models,current,test['past']))
            for group,take in groups.items():
                mask = fixed['mask'] & take[:,None,None]
                if not mask.any():
                    continue
                sample = dict(fixed,mask=mask)
                scores = []
                for name,q in models.items():
                    stat,issues = weekly(q,sample,dict(model=name,period=group,season=season,inputs=view))
                    rows.extend(v for v in stat if v['group'] in ('states','US','h0','h1','h2','h3'))
                    scores.extend(issues)
                for target,g in pd.concat(scores).groupby('target'):
                    if g.ref.nunique()<5:
                        continue
                    dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
                    ix = pd.MultiIndex.from_product([dates,list(models)],names=['ref','model'])
                    full = g.set_index(['ref','model']).reindex(ix,fill_value=0).reset_index()
                    for metric in ('wis','logwis'):
                        if g[metric].isna().any():
                            continue
                        for row in compare(full,pairs,metric,season=season,inputs=view,target=target,period=group):
                            tests.append(dict(row,issues=g.ref.nunique()))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'covid-scale-weekly.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'covid-scale-uncertainty.csv',index=False)
    pd.DataFrame(replicates).to_csv(OUT/'covid-scale-replicates.csv',index=False)
    data = pd.concat(paths,ignore_index=True)
    data.to_csv(ROOT/'current-admission-paths.csv.gz',index=False)
    by = data.groupby(['season','model'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'covid-scale-paths.csv')
    print(d.query("target=='nhsn_covid_admissions' and group=='states' and inputs=='archived'").pivot(
        index='model',columns=['season','period'],values='wis').round(2).to_string())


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
        print(len(JOBS),'COVID tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

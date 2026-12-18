"""Transfer the flu tree benchmark to RSV and COVID with each disease's own histories.

Primary comparison uses the flu settings fixed before replay. Equal-weight
seven-leaf change trees at .04 and .10 with 140 and 260 stages for counts,
520 and 900 for ED, extending the outer 5% with the shorter fit. Also test
other leaves, direct levels and nationwide gaps. Keep entire GRU members.
"""
from dataclasses import replace
from itertools import product
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

import hub_weeks
import trees
from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, MED, OUT
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from issue_uncertainty import compare
from refit import path_scores, recent_rise, reference_draws, weekly
from seasons import PAIRS
from strict import reference
from trajectory import draw_bank, files

CONFIRM = os.getenv('RESP_CONFIRM')=='1'
PREFIX = 'resp-trees-confirm' if CONFIRM else 'resp-trees'
ROOT = trees.ROOT.with_name('rp16-'+PREFIX)
SEED = 864 if CONFIRM else 832
STUDIES = dict(rsv=('rp16-rsv-paths','turn.base.gaps_changes'),
               covid=('rp16-covid-outages','growth.base.paths.outage08'))
CASES = list(product(STUDIES,trees.P.folds))
if CONFIRM:
    CASES.extend(product(STUDIES,[SEASON]))
STEPS = (140,260,520,900)
RATES = (.04,.10)
LEAVES = [7] if CONFIRM else [7,23]
GRID = list(product(['change','level','outages'],LEAVES,RATES))


def bags(season):
    return range(5) if season==SEASON else trees.BAGS


def views(season):
    return ('archived','thursday') if season==SEASON else trees.VIEWS


JOBS = [(case,bag,spec) for case in CASES for bag in bags(case[1]) for spec in GRID]


def prepare(disease,season):
    folder = ROOT/f'{disease}-{season}'
    folder.mkdir(parents=True,exist_ok=True)
    kind = 'production' if season==SEASON else 'short-term'
    problem = trees.Problem.load(f'problems/us-{disease}-{kind}-coverage.json')
    panel = trees.load(problem.panel)
    if disease=='rsv':
        j = list(panel['target_names']).index(problem.targets[0])
        assert not np.isfinite(panel['targets'][panel['dates']<np.datetime64('2024-11-02'),:,j]).any()
    study,name = STUDIES[disease]
    root = ROOT.with_name(study)
    job = next(j for j in read_jobs(root) if j['name']==name)
    scenario = trees.Scenario.from_string(job['scenario'])
    run,_,done = trees.seed_state(root,job['scenario'],job['seeds'][0])
    assert done
    source = run/f'eval_{trees.P.folds[0] if season==SEASON else season}'
    meta = json.loads((source/'manifest.json').read_text())
    assert meta['dataset_sha256']==trees.sha256(problem.panel)
    assert meta['scenario']==scenario.scenario_string
    years = list(trees.cv.training_seasons(problem,scenario,season))
    if season==SEASON:
        from chromantis.experiment.fit import fit_corrector
        assert years==[f'{y}-{y+1}' for y in range(2022,2026)] and scenario.corrector_examples=='synthetic'
        keep = np.isin(trees.cv.week_roles(panel['dates'],problem,scenario,season),['fit','validation'])
        bank = trees.ReportingErrors(panel,problem,scenario,season,keep)
        train = trees.cv.fold(panel,problem,scenario,season,inputs='scheduled_final').train
        corrector = fit_corrector(train,bank,problem,scenario,SEED)
    else:
        assert meta['held_out_season']==season and meta['fold']['training_seasons']==years
        with (source/'nowcaster.pkl').open('rb') as stream:
            corrector = pickle.load(stream)
    variants = [trees.training(panel,season,problem,seed=SEED,scenario=scenario,outages=o) for o in (False,True)]
    for (bag,unit,regular),(j,other,gaps) in zip(*variants,strict=True):
        assert bag==j
        np.testing.assert_array_equal(unit,other)
        for key in ('level','weight'):
            np.testing.assert_array_equal(regular[key],gaps[key])
        assert np.isfinite(regular['level']).all()
        assert np.isnan(gaps['X'][:,8]).sum()>np.isnan(regular['X'][:,8]).sum()
        for label,data in [('regular',regular),('outages',gaps)]:
            np.savez(folder/f'{label}-{bag}.npz',**data)
        print(disease,season,bag,len(regular['X']),flush=True)
    assert bag==len(years)==len(bags(season))-1
    test = dict(unit=unit)
    for v in views(season):
        if season==SEASON:
            eps = snapshots(disease,v)
            assert eps[0]['target_names']==eps[0]['input_names']==problem.targets
            assert not any(e['target_available'].any() or e['filled'].any() for e in eps)
            test['dates'] = np.array([e['target_dates'] for e in eps],dtype='datetime64[D]')
            test[v],test[v+'_anchor'] = trees.design(corrector.apply_batch(eps),unit)
            continue
        with np.load(reference(disease,season,v)) as f:
            fixed = dict(f)
        test['dates'] = fixed['dates']
        raw = trees.cv.score_episodes(panel,replace(problem,evaluation_inputs=v),scenario,season,disease)
        by_date = {np.datetime64(e['target_dates'][0]):e for e in trees.forecast_labels(problem,scenario,raw)}
        eps = [by_date[t] for t in fixed['dates'][:,0]]
        np.testing.assert_array_equal(eps[0]['locations'],fixed['locations'])
        np.testing.assert_array_equal(problem.targets,fixed['targets'])
        np.testing.assert_array_equal(np.array([e['target_dates'] for e in eps],dtype='datetime64[D]'),fixed['dates'])
        m = fixed['mask']
        np.testing.assert_array_equal(np.stack([e['target_values'] for e in eps])[m],fixed['truth'][m])
        assert np.stack([e['target_available'] for e in eps])[m].all()
        if v=='archived':
            assert not any(e['filled'].any() for e in eps)
            test['past'] = recent_rise(eps,fixed['age'])
        test[v],test[v+'_anchor'] = trees.design(corrector.apply_batch(eps),unit)
    np.savez(folder/'test.tmp.npz',**test)
    (folder/'test.tmp.npz').replace(folder/'test.npz')


def fit(index):
    (disease,season),bag,(kind,leaves,rate) = JOBS[index]
    folder = ROOT/f'{disease}-{season}'
    label = 'outages' if kind=='outages' else 'regular'
    with np.load(folder/f'{label}-{bag}.npz') as data,np.load(folder/'test.npz') as test:
        x = data['X']
        change = kind!='level'
        z = np.stack([test[v] for v in views(season)])
        base = np.stack([test[v+'_anchor'] for v in views(season)])
        q = trees.predict(x,data['level']-change*data['anchor'],data['weight'],
                          z.reshape(-1,x.shape[1]),leaves,rate,SEED+bag,STEPS)
        q = q.reshape(len(STEPS),*base.shape,len(LEVELS))
        q = (q+change*base[...,None]).clip(min=0)**4*test['unit'][...,None]
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q.astype('float32'))
        path.with_suffix('.tmp.npz').replace(path)
        print(index,disease,season,bag,kind,leaves,rate,q.shape)


def rounded(q):
    assert q.ndim==5 and q.shape[-2]==2  # quantile, issue, horizon, target, location
    z = q.copy()
    z[:,:,:,0] = np.floor(z[:,:,:,0]+.5)
    z[:,:,:,1] = z[:,:,:,1].clip(0,1)
    return z


def ensembles(case):
    members = bags(case[1])
    for label,leaves in product(['change','level','outages'],LEAVES):
        average = 0.
        for rate in RATES:
            q = 0.
            for bag in members:
                index = JOBS.index((case,bag,(label,leaves,rate)))
                with np.load(ROOT/f'pred-{index}.npz') as f:
                    q = q+f['q'].astype(float)/len(members)
            average = average+q/len(RATES)
            for step,v in zip(STEPS,q):
                yield f'{label}-{leaves}-{rate}-{step}',np.moveaxis(v,-1,1)
        short,long = average[:2].mean(0),average[2:].mean(0)
        z = short.copy()
        z[:,:,:,1] = long[:,:,:,1]
        z[:,:,:,1,:,:3] = np.minimum(z[:,:,:,1,:,:3],short[:,:,:,1,:,:3])
        z[:,:,:,1,:,-3:] = np.maximum(z[:,:,:,1,:,-3:],short[:,:,:,1,:,-3:])
        yield f'{label}-{leaves}',np.moveaxis(z,-1,1)


def adjusted(models):
    """Use the tree's trend without transferring its entire level to the neural forecast."""
    parent,tree = models['parent'],models['outages-7']
    # Smoothly offset near-zero values by 2 admissions or .01 ED percentage points.
    unit = np.array([2.,.0001])[:,None]
    delta = np.log((parent[MED]+unit)/(tree[MED]+unit))
    offset = delta.mean(1,keepdims=True)-delta
    for fraction in (.5,1.):
        q = (parent+unit)*np.exp(fraction*offset)-unit
        models[f'trend-{fraction}'] = rounded(q.clip(min=0))
    models['anchor'] = rounded(((tree+unit)*np.exp(.5*delta[:,:1])-unit).clip(min=0))


def rank():
    rows,issues,paths,tests = [],[],[],[]
    for disease,season in CASES:
        folder = ROOT/f'{disease}-{season}'
        study,name = STUDIES[disease]
        root = ROOT.with_name(study)
        job = next(j for j in read_jobs(root) if j['name']==name)
        pooled = dict(ensembles((disease,season)))
        for j,v in enumerate(views(season)):
            info = dict(inputs=v,season=season)
            fall = season==SEASON
            path = benchmark(disease,v) if fall else reference(disease,season,v)
            with np.load(path) as f,np.load(folder/'test.npz') as test:
                fixed = dict(f)
                fixed['past'] = recent_rise(snapshots(disease,v),fixed['age']) if fall else test['past']
                np.testing.assert_array_equal(fixed['dates'],test['dates'])
            a,b = PAIRS[disease][:2]
            models = dict(parent=fixed[a],original_gru=fixed[b],half=rounded((fixed[a]+fixed[b])/2))
            if fall:
                models['submitted'] = fixed['submitted']
                np.testing.assert_array_equal(models['half'],fixed['half'])
            else:
                with np.load(root/'paired'/name/f'{disease}-{season}-{v}.npz') as f:
                    for key in ('locations','targets','dates'):
                        np.testing.assert_array_equal(f[key],fixed[key])
                    models['gap_gru'] = f['q']
            models.update({k:rounded(z[j]) for k,z in pooled.items()})
            for k in ('change-7','outages-7'):
                for ref in ('parent','half','gap_gru'):
                    if ref in models:
                        models[k+'+'+ref] = rounded((models[k]+models[ref])/2)
            keep = ['parent','original_gru','half','gap_gru','change-7','outages-7',
                    'change-7+half','change-7+gap_gru','outages-7+gap_gru']
            if CONFIRM:
                adjusted(models)
                keep += ['level-7','outages-7+parent','outages-7+half','trend-0.5','trend-1.0','anchor']
                keep = [k for k in keep if k in models]
            for k,q in models.items():
                scores,weeks = weekly(q,fixed,dict(**info,model=k))
                rows.extend(scores)
                issues.extend(weeks)
            np.savez_compressed(folder/f'{v}-weekly.npz',**{k:models[k] for k in keep})
            x = reference_draws(disease,v,fixed) if fall else draw_bank(files(job,season,v,root),fixed,v,continuous=True)
            ids = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
            examples = {k:[] for k in keep}
            for i,day in enumerate(x):
                order = np.argsort(day,axis=0,kind='stable')
                window = {k:fixed[k][i:i+1] for k in ('past','mask','truth','dates')}
                window.update({k:fixed[k] for k in ('locations','targets')})
                for k in keep:
                    z = match_quantiles(order,models[k][:,i])
                    examples[k].append(z[ids])
                    if fixed['mask'][i].all(0).any():
                        paths.append(path_scores(z[None],window,dict(**info,model=k)))
            np.savez_compressed(folder/f'{v}-paths.npz',**{k:np.stack(z) for k,z in examples.items()},
                **{k:fixed[k] for k in ('dates','locations','targets','truth','mask','age','past')},member=ids)
            del x
            print(disease,season,v,'done',flush=True)
    weekly_data = pd.concat(issues)
    weekly_data.to_csv(ROOT/'issues.csv.gz',index=False)
    for (target,season,v),g in weekly_data.groupby(['target','season','inputs']):
        candidates = set(g.model.unique())
        pairs = [(k,b) for k in sorted(candidates) if k.count('-')<=1
                 for b in ('half','gap_gru','parent','change-7','submitted') if k!=b and b in candidates]
        for metric in ('wis','logwis'):
            if g[metric].notna().all():
                tests.extend(compare(g,pairs,metric,season=season,target=target,inputs=v))
    weekly_data['ref'] = weekly_data.ref.astype(str)
    hub_weeks.summarize(weekly_data[weekly_data.season!=SEASON]).to_csv(OUT/f'{PREFIX}-hub.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{PREFIX}-uncertainty.csv',index=False)
    d = pd.concat(paths,ignore_index=True)
    d.to_csv(ROOT/'paths.csv.gz',index=False)
    by = d.assign(area=np.where(d.location=='US','US','states')).groupby(['season','inputs','target','model','area'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/f'{PREFIX}-paths.csv')
    data = pd.DataFrame(rows)
    data.to_csv(OUT/f'{PREFIX}-weekly.csv',index=False)
    print(data.query("model in @keep and inputs=='archived' and group=='states'").pivot(
        index=['season','target'],columns='model',values='wis').round(4).to_string())
    if CONFIRM:
        from resp_shape import paired
        paired(PREFIX)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare(*CASES[int(sys.argv[2])])
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'pooled RSV and COVID tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

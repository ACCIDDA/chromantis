"""Withhold the latest Wednesday ED week in 2025–26 on exactly the same epidemic."""
from contextlib import chdir
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import delay_trees as delay
import ed_trees as ed
import trees
from chromantis.experiment import fit
from fall import OUT, LEVELS
from issue_uncertainty import compare
from seasons import sources, read_model
from strict import original, replay_path, reference
from trajectory import files, draw_bank

S = '2025-2026'
ROOT = ed.ROOT.with_name('rp16-ed-mask')
TREES = [i for i,j in enumerate(delay.JOBS) if j[0]==S]
N = 40
VIEWS = ('archived','withheld')


def members():
    job = next(j for j in ed.read_jobs(ed.NETWORK) if j['name']=='base.weekly.change2')
    return sources('b7',S)+sources('holidays',S)+files(job,S,'reported',ed.NETWORK)


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    panel = trees.load(trees.PANEL)
    problem = replace(trees.P,evaluation_inputs='archived')
    eps = fit.forecast_labels(problem,trees.S,fit.cv.score_episodes(panel,problem,trees.S,S,'flusight'))
    attempt,_,done = trees.seed_state(trees.FLU,trees.S.scenario_string,416)
    assert done
    with (attempt/f'eval_{S}'/'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    with np.load(trees.ROOT/f'{S}-test.npz') as test:
        by_day = {np.datetime64(e['target_dates'][0],'D'):e for e in eps}
        eps = [by_day[t] for t in test['dates'][:,0]]
        x,a = trees.design(corrector.apply_batch(eps),test['unit'])
        np.testing.assert_array_equal(x,test['archived'])
        np.testing.assert_array_equal(a,test['archived_anchor'])
        late = [fit.hide_reports(e,'ed-delay') for e in eps]
        z,b = trees.design(corrector.apply_batch(late),test['unit'])
        assert not np.isfinite(z[:,:,1,:,8]).any()
        # Both arms use the same rise, visible even when the latest week is hidden.
        h = np.stack([np.where(e['available'][-5:,1],e['values'][-5:,1],np.nan) for e in eps])
        current = np.isfinite(h[:,-1])
        np.testing.assert_array_equal(current,test['age'][:,1]==0)
        before = h[:,:2].mean(1)
        delta = h[:,2:4].mean(1)-before
        past = np.where(current & (delta>=np.maximum(.1*before,.0005)),delta,np.nan)
        np.savez(ROOT/'test.tmp.npz',X=[x,z],anchor=[a,b],unit=test['unit'],past=past,current=current)
        (ROOT/'test.tmp.npz').replace(ROOT/'test.npz')


def network(i):
    import torch
    src = members()[i]
    run = original(src.parents[2]).resolve()
    fold = run/f'eval_{S}'
    meta = json.loads((fold/'manifest.json').read_text())
    assert meta['fold']['training_seasons']==['2022-2023','2023-2024','2024-2025']
    prior = replay_path(src.parents[2])/src.relative_to(src.parents[2]) if i<32 else (
        ed.NETWORK/'replay-archived'/src.relative_to(ed.NETWORK))
    dest = (ROOT/f'pred-{i}.npz').resolve()
    with chdir(run.parents[5]):
        assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
        p = replace(fit.Problem.load(meta['problem']),evaluation_inputs='archived',evaluation_draws=1,
                    evaluation_covariate_errors=False)
        sc = fit.Scenario.from_string(meta['scenario'])
        assert list(p.input_names(sc.input_set))==['nhsn_flu_admissions',ed.TARGET]
        model = fit.load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
        if sc.reconstruction_labels:
            model = fit.ForecastSlice(model,p.future_indices(sc))
        with (fold/'nowcaster.pkl').open('rb') as stream:
            corrector = pickle.load(stream)
        def transform(eps):
            hidden = [fit.hide_reports(e,'ed-delay') for e in fit.forecast_labels(p,sc,eps)]
            return fit.view_inputs(src.parent.name,hidden,corrector,p,sc,meta['seed'],meta['eval_members'],
                                   bool(model.config.get('direct_quantiles')))
        with TemporaryDirectory() as folder:
            fit.training.evaluate_hubs(model,fit.load(meta['dataset']),p,sc,S,meta['seed'],meta['eval_members'],
                                      'cpu',Path(folder),prepare=transform)
            tmp = dest.with_suffix('.tmp.npz')
            tmp.write_bytes((Path(folder)/'forecasts.npz').read_bytes())
    with np.load(tmp) as new, np.load(prior) as old:
        for key in ('locations','target_dates','truth','mask','forecast_cutoff_utc_flusight',
                    'covariates_available_flusight','covariates_filled_flusight'):
            if key in old:
                np.testing.assert_array_equal(old[key],new[key])
        avail = old['available_flusight']
        avail[:,-1,1] = False
        np.testing.assert_array_equal(new['available_flusight'],avail)
        assert not new['filled_flusight'].any() and np.isfinite(new['quantiles']).all()
    tmp.replace(dest)


def tree(i):
    # Regenerate deterministic trees because staged predictions were cached without estimators.
    j = TREES[i-N]
    _,arm,bag,rate = delay.JOBS[j]
    with np.load(delay.ROOT/f'{S}-{arm}-{bag}.npz') as train, np.load(ROOT/'test.npz') as test:
        x,z,a = train['X'],test['X'],test['anchor']
        q = trees.predict(x,train['level']-train['anchor'],train['weight'],z.reshape(-1,x.shape[1]),
                          7,rate,704+bag,delay.STEPS)
        q = q.reshape(len(delay.STEPS),*a.shape,len(LEVELS))
        q = ((q+a[...,None]).clip(min=0)**4*test['unit'][...,None]).astype('float32')
        with np.load(delay.ROOT/f'pred-{j}.npz') as old:
            np.testing.assert_allclose(q[:,0],old['q'][:,trees.VIEWS.index('archived')],atol=1e-7,rtol=1e-6)
        path = ROOT/f'pred-{i}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q)
        path.with_suffix('.tmp.npz').replace(path)


def rank():
    with np.load(reference('flu',S)) as f, np.load(ROOT/'test.npz') as test:
        base = dict(f)
        current,past = test['current'],test['past']
    banks = {}
    for arm in delay.ARMS:
        paths = [ROOT/f'pred-{N+k}.npz' for k,j in enumerate(TREES) if delay.JOBS[j][1]==arm]
        q = 0.
        for path in paths:
            with np.load(path) as f:
                q = q+f['q'].astype(float)/len(paths)
        banks[arm] = q
    runs = [ROOT/f'pred-{i}.npz' for i in range(N)]
    results,issues = [],[]
    for v,view in enumerate(VIEWS):
        fixed = base.copy()
        if v:
            for name,paths in [('b7',runs[:24]),('holidays',runs[24:32])]:
                fixed[name] = read_model(paths,base['dates'][:,0],base['locations'],base['targets'])
            draws = draw_bank(runs[32:],base,'archived',continuous=True)
        else:
            draws,_ = ed.template(S,'archived',base)
        half = (fixed['b7']+fixed['holidays'])/2
        half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
        options = {}
        for arm,bank in banks.items():
            q = bank[:,v]
            models = ed.combine_ed(dict(half=half,half_gaps=half),(q[:2].mean(0),q[2:].mean(0)),base['age'],True)
            if arm=='usual':
                options.update({k:models[k] for k in ('half','mix','shift','scale','quarter')})
            else:
                options['trained_delay'] = models['mix']
        if not v:
            orig = ed.forecasts(S,'archived',base)
            for k in ('half','mix'):
                np.testing.assert_allclose(options[k][:,:,:,1],orig[k][:,:,:,1],atol=1e-7)
        # Current ED available in the original archive. Keep this task set and the rise fixed.
        fixed['mask'] = base['mask'] & current[:,None,None,:]
        d = ed.evaluate_paths(fixed,options,draws,past,ROOT/view,True)
        del draws
        for name,q in options.items():
            rows,weeks = ed.weekly(q,fixed,dict(model=name,inputs=view))
            results.extend(r for r in rows if r['target']==ed.TARGET and r['group'] in ('states','US','h0','h1','h2','h3'))
            issues.append(weeks[1].assign(model=view+'-'+name))
        d = d[d.location!='US'].copy()
        d['model'] = view+'-'+d.model
        d.to_csv(ROOT/f'{view}-states.csv.gz',index=False)
    weekly = pd.concat(issues)
    paths = pd.concat([pd.read_csv(ROOT/f'{v}-states.csv.gz',parse_dates=['ref']) for v in VIEWS])
    pairs = [(v+'-'+k,v+'-half') for v in VIEWS for k in options if k!='half']
    pairs += [('withheld-'+k,'archived-'+k) for k in options]
    pairs += [(v+'-trained_delay',v+'-mix') for v in VIEWS]
    stats = []
    for metric in ('wis','direction_rps','peak_week_rps','peak_wis','large_brier'):
        if metric=='wis':
            d = weekly
        else:
            g = paths.dropna(subset=[metric]).groupby(['ref','model'])
            d = g[metric].mean().to_frame().assign(n=g.size()).reset_index()
        dates = pd.date_range(base['dates'][0,0],base['dates'][-1,0],freq='7D')
        idx = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
        d = d.set_index(['ref','model']).reindex(idx,fill_value=0).reset_index()
        for row in compare(d,pairs,metric,season=S):
            stats.append(dict(row,issues=(d.n>0).sum()//d.model.nunique()))
    pd.DataFrame(results).to_csv(OUT/'flu-ed-mask.csv',index=False)
    scores = pd.DataFrame(stats)
    scores.to_csv(OUT/'flu-ed-mask-uncertainty.csv',index=False)
    print(scores.pivot(index=['model','baseline'],columns='metric',values='change_pct').round(2).to_string())


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='fit':
        i = int(sys.argv[2])
        network(i) if i<N else tree(i)
    elif sys.argv[1]=='rank':
        rank()
    else:
        assert len(set(members()))==N
        todo = [i for i in range(N+len(TREES)) if not (ROOT/f'pred-{i}.npz').exists()]
        print(N,'saved network replays and',len(TREES),'tree reconstructions,',len(todo),'remaining')
        print(','.join(map(str,todo)))

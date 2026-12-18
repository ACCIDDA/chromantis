"""Can rescaling the admission input replace training on smaller waves?

Use archived Wednesdays with current admissions. For each saved COVID growth
GRU, multiply corrected admission inputs by a single national factor, keep ED
as observed and divide sampled counts by that same factor. Primary factor is
the median admissions/ED ratio in fitting seasons divided by that in the
12 visible weeks, clipped to [0.5, 2]. Compare with no adjustment in the
ordinary fits, then with fits trained on smaller waves. Check admission level
alone and a fixed doubling. Average scores over the two learning rates.
"""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from chromantis.experiment import fit
from chromantis.experiment.planner import read_jobs, seed_state
from covid_anchor import sensitivity
from fall import OUT
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from refit import path_scores, sampled_quantiles, weekly
from strict import reference
from trajectory import files, round_draws

ROOT = Path('data/experiments/rp16-covid-ratio')
CASES = list(product(['2024-2025','2025-2026',SEASON],['base','slow'],['none','admissions']))


def factors(panel,p,season,eps):
    years = set(p.training_folds)-{season}
    use = np.isin(p.fold_labels(panel['dates']),list(years))
    assert panel['locations'][-1]=='US' and tuple(p.target_units)==('count','proportion')
    a,e = [list(panel['target_names']).index(t) for t in p.targets]
    y = panel['targets'][use,-1][:,[a,e]]
    assert (y[:,0]>0).all()
    valid = np.isfinite(y[:,1])&(y[:,1]>0)
    typical = np.median(y[valid,0]/y[valid,1])
    level = np.median(y[:,0])
    rows = []
    for ep in eps:
        assert tuple(ep['input_names'])==p.targets and ep['locations'][-1]=='US'
        assert not ep['filled'].any()
        x,z = np.where(ep['available'],ep['values'],np.nan)[:,:,-1].T
        paired = np.isfinite(x)&(x>0)&np.isfinite(z)&(z>0)
        assert paired.sum()>=6 and np.isfinite(x[-1])
        ratio = np.median(x[paired]/z[paired])
        rows.append(dict(ref=ep['target_dates'][0],weeks=paired.sum(),training_ratio=typical,
                         recent_ratio=ratio,training_level=level,recent_level=np.nanmedian(x),
                         ratio=np.clip(typical/ratio,.5,2.),level=np.clip(level/np.nanmedian(x),.5,2.),
                         twice=2.,original=1.))
    return pd.DataFrame(rows)


@torch.no_grad()
def predict(model,ep,factor):
    # Same chunks and random stream as training.evaluate. Only the counts change.
    chunk = fit.training.EVAL_CHUNK
    assert 512%chunk==0
    x = ep['values'].copy()
    x[:,0] *= factor
    args = dict(values=torch.as_tensor(x[None]),available=torch.as_tensor(ep['available'][None]),
                calendar=torch.as_tensor(fit.training.calendar([ep['context_dates'][-1]])),
                locations=list(ep['locations']),members=chunk)
    samples = torch.cat([model(**args) for _ in range(512//chunk)]).numpy()[:,0]
    samples[:,:,0] /= factor
    return samples


def collect(season,rate,arm):
    dest = ROOT/'-'.join([season,rate,arm])
    dest.mkdir(parents=True,exist_ok=True)
    fall = season==SEASON
    root = ROOT.with_name('rp16-covid-refit' if fall else 'rp16-covid-amplitude')
    p = fit.Problem.load(root/'problem.json')
    name = f'growth.{rate}.paths.changes.{arm}'
    job = next(j for j in read_jobs(root) if j['name']==name)
    sc = fit.Scenario.from_string(job['scenario'])
    meta = json.loads((root/'experiment.json').read_text())
    assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
    panel = fit.load(meta['dataset'])
    if fall:
        eps = snapshots('covid','archived')
        source = [root/'fall'/name/'archived'/f's{seed}.npz' for seed in job['seeds']]
    else:
        ep = fit.cv.score_episodes(panel,replace(p,evaluation_inputs='archived'),sc,season,'covid')
        eps = fit.forecast_labels(p,sc,ep)
        source = files(job,season,'archived',root)
    with np.load(benchmark('covid','archived') if fall else reference('covid',season)) as f:
        take = (f['age'][:,0,:-1]==0).all(1)&f['mask'][:,:,0,:-1].any((1,2))
        test = {k:f[k][take] for k in ('age','dates','truth','mask')}
        test.update(locations=f['locations'],targets=f['targets'])
    dates = np.array([e['target_dates'] for e in eps],dtype='datetime64[D]')
    ix = np.searchsorted(dates[:,0],test['dates'][:,0])
    np.testing.assert_array_equal(dates[ix],test['dates'])
    scale = factors(panel,p,season,[eps[i] for i in ix])
    scale.to_csv(dest/'factors.csv',index=False)
    # Recover the original random stream through omitted issues in the historical folds.
    arms = ['original','ratio','level','twice']
    banks = {k:np.empty((len(ix),4096,4,2,52),dtype=np.float32) for k in arms}
    assert len(job['seeds'])==8
    for j,(seed,file) in enumerate(zip(job['seeds'],source,strict=True)):
        run,_,done = seed_state(root,job['scenario'],seed)
        fold = run/f'eval_{season}'
        m = json.loads((fold/'manifest.json').read_text())
        assert done and m['seed']==seed and m['scenario']==sc.scenario_string and m['problem_sha256']==p.hash
        assert set(m['fold']['training_seasons'])==set(p.training_folds)-{season}
        net = fit.load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
        model = fit.ForecastSlice(net,p.future_indices(sc)).eval()
        with (fold/'nowcaster.pkl').open('rb') as stream:
            corrector = pickle.load(stream)
        corrected = [corrector.apply_batch([e])[0] for e in eps] if fall else corrector.apply_batch(eps)
        with np.load(file) as saved:
            np.testing.assert_array_equal(saved['target_dates'].astype('datetime64[D]'),dates)
            np.testing.assert_array_equal(saved['locations'],test['locations'])
            np.testing.assert_array_equal(saved['target_names'],test['targets'])
            np.testing.assert_array_equal(saved['cutoffs' if fall else 'forecast_cutoff_utc_covid'],
                                          [e['forecast_cutoff_utc'] for e in eps])
            prior = saved['samples'][ix]
        torch.manual_seed(seed+1000)
        members = slice(512*j,512*(j+1))
        for i,e in enumerate(corrected):
            if fall:
                if i not in ix:
                    continue
                torch.manual_seed(seed+1000)
            state = torch.get_rng_state()
            original = predict(model,e,1.)
            if i not in ix:
                continue
            t = np.searchsorted(ix,i)
            # CPU kernels differ slightly across nodes. Compare each native
            # draw, including near-zero counts, and retain the published replay
            # as the baseline. A changed seed would break member alignment.
            np.testing.assert_allclose(original[:,:,0],prior[t,:,:,0],atol=.1,rtol=.003)
            np.testing.assert_allclose(original[:,:,1],prior[t,:,:,1],atol=1e-6,rtol=.003)
            banks['original'][t,members] = prior[t]
            for key in arms[1:]:
                torch.set_rng_state(state)
                banks[key][t,members] = predict(model,e,scale[key].iloc[t])
        print(name,season,seed,flush=True)
    rows,issues,paths = [],[],[]
    for key,x in banks.items():
        assert np.isfinite(x).all()
        round_draws(x,'covid')
        info = dict(model=f'{rate}.{arm}.{key}',season=season,inputs='current')
        r,w = weekly(sampled_quantiles(x),test,info)
        rows.extend(r)
        issues.extend(w)
        d = path_scores(x,test,info)
        by = d.assign(area=np.where(d.location=='US','US','states')).groupby(['ref','target','area'])
        paths.append(by.mean(numeric_only=True).assign(**info,n=by.size()).reset_index())
        member = np.random.default_rng(968).choice(4096,128,replace=False)
        np.savez_compressed(dest/f'{key}.npz',samples=x[:,member],member=member,seeds=job['seeds'],**test)
    pd.concat(paths).to_csv(dest/'paths.csv',index=False)
    pd.concat(issues).to_csv(dest/'issues.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'weekly.tmp.csv',index=False)
    (dest/'weekly.tmp.csv').replace(dest/'weekly.csv')


def rank():
    pairs = [(arm+'.'+k,arm+'.original') for arm in ('none','admissions') for k in ('ratio','level','twice')]
    pairs += [('none.'+k,'admissions.original') for k in ('ratio','level','twice','original')]
    changes = []
    for key in ['factors','issues','paths','weekly']:
        df = pd.concat(pd.read_csv(ROOT/'-'.join(case)/f'{key}.csv').assign(season=case[0]) for case in CASES)
        if key=='factors':
            assert df.drop_duplicates().groupby(['season','ref']).size().eq(1).all()
            df = df.drop_duplicates()
        elif key=='issues':
            changes.extend(sensitivity(df,['wis','logwis'],pairs))
        elif key=='paths':
            # Only two complete four-week windows with current admissions in fall 2026.
            changes.extend(sensitivity(df[(df.area=='states')&(df.season!=SEASON)],
                                       ['peak_week_rps','peak_wis','reversal_brier'],pairs))
        df.to_csv(OUT/f'covid-ratio-{key}.csv',index=False)
    pd.DataFrame(changes).to_csv(OUT/'covid-ratio-comparisons.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        case = CASES[int(sys.argv[2])]
        if not (ROOT/'-'.join(case)/'weekly.csv').is_file():
            collect(*case)
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,case in enumerate(CASES) if not (ROOT/'-'.join(case)/'weekly.csv').is_file()]
        print(len(CASES),'saved ensembles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

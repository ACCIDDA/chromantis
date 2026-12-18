"""Stop updating both COVID feeds on otherwise normal dates, including revisions of older weeks."""
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from chromantis.experiment import fit
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, OUT
from refit import path_scores, weekly
from seasons import read_model
from trajectory import draw_bank, files

ROOT = Path('data/experiments/rp16-covid-outages')
DEST = ROOT/'frozen'
NAMES = ['growth.base.paths.'+k for k in ('unchanged','outage08','outage25','oneweek25')]
NAMES.append('quantile.base.paths.unchanged')
LAGS = (1,3,6)
CASES = [(s,n) for s in ('2024-2025','2025-2026') for n in NAMES]


def freeze(src,issue,lag):
    """Move the last available archive into the later issue's 12-week window."""
    assert 0<lag<12 and src['context_dates'][lag:]==issue['context_dates'][:-lag]
    assert src['forecast_cutoff_utc']<issue['forecast_cutoff_utc']
    assert not src['filled'].any() and not src['known_final'].any()
    assert 'covariates' not in issue and src['input_names']==issue['input_names']==issue['target_names']
    x = issue.copy()
    for key in ['values','available','filled','known_final']:
        x[key] = np.zeros_like(issue[key])
        x[key][:-lag] = src[key][lag:]
    assert x['available'][-lag-1,0].all() and not x['available'][-lag:].any()
    return x


def windows(fixed):
    a = fixed['age'][:,0,fixed['locations']!='US']
    assert (a==a[:,:1]).all() and (np.diff(fixed['dates'][:,0]).astype(int)==7).all()
    # Compare all three delays on the same target issues. Require no real admission gap in between.
    ok = np.convolve((a[:,0]==0).astype(int),np.ones(max(LAGS)+1),mode='valid')
    return np.flatnonzero(ok==max(LAGS)+1)+max(LAGS)


def subset(fixed,ix):
    return {k:v[ix] if k in ('dates','truth','mask','age') else v for k,v in fixed.items()}


def bank(panel,p,season,steps=7):
    """Continuations from complete training-season blocks. Joint across states and targets."""
    labels = p.fold_labels(panel['dates'])
    assert (np.diff(panel['dates'].astype('datetime64[D]')).astype(int)==7).all()
    index = np.arange(len(labels)-steps)[:,None]+np.arange(steps+1)
    keep = np.isin(labels,list(set(p.training_folds)-{season}))
    index = index[keep[index].all(1)&(labels[index]==labels[index[:,:1]]).all(1)]
    assert season not in labels[index]
    x = panel['targets'][:,:,[list(panel['target_names']).index(k) for k in p.targets]]
    blocks = x[index].transpose(0,1,3,2)
    blocks = blocks[np.isfinite(blocks).all((1,2,3))].astype(float)
    assert len(blocks)>=50
    # Stabilize weekly ratios in low-volume states. Resample a single donor block per complete path.
    offset = np.array([5.,.0005])[:,None]
    return (blocks+offset)/(blocks[:,:1]+offset)


def continue_paths(x,ratios):
    # x is the last forecast before the outage. Keep each overlapping week exactly as issued.
    rng = np.random.default_rng(61217)
    donor = rng.integers(len(ratios),size=x.shape[1])
    # Reuse the same draws for successive issues in a real outage.
    result = np.concatenate([x,x[:, :, -1:]*ratios[donor,1:]],axis=2)
    result[:,:,:,0] = result[:,:,:,0].clip(min=0)
    result[:,:,:,1] = result[:,:,:,1].clip(0,1)
    return result


def extend(x,lags,ratios):
    series = continue_paths(x,ratios)
    return np.stack([z[:,lag:lag+4] for z,lag in zip(series,lags)])


def replay(fold,scenario,problem,season,seed,frozen,folder):
    import torch
    meta = json.loads((fold/'manifest.json').read_text())
    assert meta['problem_sha256']==problem.hash and meta['scenario']==scenario.scenario_string
    assert meta['held_out_season']==season and meta['seed']==seed and meta['eval_members']==512
    assert set(meta['fold']['training_seasons'])==set(problem.training_folds)-{season}
    model = fit.load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
    model = fit.ForecastSlice(model,problem.future_indices(scenario))
    with (fold/'nowcaster.pkl').open('rb') as f:
        corrector = pickle.load(f)
    for lag,eps in frozen.items():
        dest = folder/str(lag)/str(seed)
        dest.mkdir(parents=True)
        torch.manual_seed(seed+1000)
        fit.training.evaluate(model,corrector.apply_batch(eps),512,'cpu',dest,keep_samples=scenario.save_samples)
        with np.load(dest/'forecasts.npz') as f:
            assert not f['filled'].any()
            if lag=='admissions':
                assert not f['available'][:,:,0].any()
                np.testing.assert_array_equal(f['available'][:,:,1],np.stack([e['available'][:,1] for e in eps]))
            else:
                assert not f['available'][:,-lag:].any()
            np.testing.assert_array_equal(f['forecast_cutoff_utc'],[e['forecast_cutoff_utc'] for e in eps])


def collect(season,name):
    job = next(j for j in read_jobs(ROOT) if j['name']==name)
    p = fit.Problem.load(ROOT/'problem.json')
    scenario = fit.Scenario.from_string(job['scenario'])
    meta = json.loads((ROOT/'experiment.json').read_text())
    assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
    panel = fit.load(meta['dataset'])
    with np.load(ROOT.parent/'rp16-strict'/'archived'/f'covid-{season}.npz') as f:
        fixed = {k:f[k] for k in ('dates','truth','mask','age','locations','targets')}
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    ix = windows(fixed)
    ep = fit.cv.score_episodes(panel,replace(p,evaluation_inputs='archived'),scenario,season,'covid')
    lookup = {e['target_dates'][0]:e for e in fit.forecast_labels(p,scenario,ep)}
    ep = [lookup[str(t)] for t in fixed['dates'][:,0]]
    frozen = {lag:[freeze(ep[i-lag],ep[i],lag) for i in ix] for lag in LAGS}
    archive = files(job,season,'archived',ROOT)
    with np.load(ROOT/'paired'/name/f'covid-{season}-archived.npz') as f:
        np.testing.assert_array_equal(f['dates'],fixed['dates'])
        saved = f['q']
    draws = draw_bank(archive,fixed,'archived',continuous=True) if scenario.save_samples else None
    rows,details,paths = [],[],[]
    def record(model,delay,indices,q,x):
        test = subset(fixed,indices)
        info = dict(model=model,season=season,delay=str(delay))
        a,b = weekly(q,test,info)
        # Only use overall, geographic and horizon slices. Stored ages describe the original archives.
        rows.extend(r for r in a if r['group'] in ('states','US','h0','h1','h2','h3'))
        details.extend(b)
        if x is not None:
            x[:,:,:,0] = np.floor(x[:,:,:,0].clip(min=0)+.5)
            x[:,:,:,1] = x[:,:,:,1].clip(0,1)
            z = path_scores(x,test,info)
            g = z[z.location!='US'].groupby(['season','target','ref','model','delay'])
            paths.append(g.mean(numeric_only=True).assign(n=g.size()).reset_index())

    def fallback(indices,lags,delay):
        sources = indices-lags
        assert (fixed['age'][sources,0,0]==0).all()
        horizon = np.minimum(lags[:,None]+np.arange(4),3)
        repeat = np.stack([saved[:,i][:,h] for i,h in zip(sources,horizon)],axis=1)
        carry = np.stack([draws[i][:,h] for i,h in zip(sources,horizon)])
        record('repeat_last_week',delay,indices,repeat,carry)
        extended = extend(draws[sources],lags,bank(panel,p,season))
        # Match the same eight-seed mixture convention used for the neural forecasts.
        pieces = extended.reshape(len(indices),8,512,4,2,52)
        # combine expects seed before quantile within each issue.
        qs = np.quantile(pieces,LEVELS,axis=2).transpose(1,2,0,3,4,5)
        assert qs.shape==(len(indices),8,len(LEVELS),4,2,52)
        qs[:,:,:,:,0] = np.floor(qs[:,:,:,:,0]+.5)
        from chromantis.evaluation.ensembles import combine
        q = np.empty_like(saved[:,indices])
        for j in range(len(indices)):
            for c in range(2):
                q[:,j,:,c] = combine([dict(values=qs[j],channels=[0,1])],c,'mixture')
        q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
        for j,lag in enumerate(lags):
            if lag<4:
                q[:,j,:4-lag] = repeat[:,j,:4-lag]
        record('continue_from_training',delay,indices,q,extended)

    with TemporaryDirectory() as folder:
        for run,seed in zip(files(job,season,'reported',ROOT),job['seeds']):
            replay(run.parents[1],scenario,p,season,seed,frozen,Path(folder))
            print(name,season,seed,flush=True)
        for lag in LAGS:
            test = subset(fixed,ix)
            results = [Path(folder)/str(lag)/str(seed)/'forecasts.npz' for seed in job['seeds']]
            q = read_model(results,test['dates'][:,0],test['locations'],test['targets'])
            x = draw_bank(results,test,'frozen') if draws is not None else None
            record(name,lag,ix,q,x)
            if name==NAMES[0]:
                fallback(ix,np.full(len(ix),lag),lag)
    stale = np.flatnonzero(fixed['age'][:,0,0]>0)
    record(name,'observed',stale,saved[:,stale],None if draws is None else draws[stale])
    if name==NAMES[0]:
        fallback(stale,fixed['age'][stale,0,0].astype(int),'observed')
    DEST.mkdir(exist_ok=True)
    key = DEST/f'{season}-{name}'
    pd.concat(details).to_csv(str(key)+'-issues.csv',index=False)
    if paths:
        pd.concat(paths).to_csv(str(key)+'-paths.csv',index=False)
    pd.DataFrame(rows).to_csv(str(key)+'-summary.csv',index=False)


def rank():
    from issue_uncertainty import compare
    for suffix in ('summary','issues','paths'):
        d = pd.concat(pd.read_csv(DEST/f'{s}-{n}-{suffix}.csv',dtype={'delay':str})
                      for s,n in CASES if suffix!='paths' or not n.startswith('quantile.'))
        by = ['season','target','delay']
        keys = by+['group' if suffix=='summary' else 'ref']
        expected = len(NAMES)+2-int(suffix=='paths')
        assert d.groupby(keys).n.nunique().eq(1).all() and d.groupby(keys).model.nunique().eq(expected).all()
        assert not d.duplicated(keys+['model']).any()
        if suffix=='summary':
            d.to_csv(OUT/'covid-frozen.csv',index=False)
            print(d.query("group=='states' and target.str.startswith('nhsn')").pivot(
                index='model',columns=['season','delay'],values='wis').round(2).to_string())
            continue
        if suffix=='paths':
            stat = d.groupby(by+['model'])
            # All included issues have the same 51 locations per target.
            assert stat.n.nunique().eq(1).all()
            stat.mean(numeric_only=True).assign(n=stat.n.sum()).to_csv(OUT/'covid-frozen-paths.csv')
        rows = []
        for (season,target,delay),data in d[d.delay!='observed'].groupby(by):
            metrics = ['wis','logwis'] if suffix=='issues' else [
                'peak_week_rps','peak_wis','total_wis','reversal_brier','large_brier']
            pairs = [(name,base) for name in data.model.unique() for base in NAMES[:2] if name!=base]
            # Leave holes in the time axis to resample contiguous calendar blocks.
            dates = pd.date_range(data.ref.min(),data.ref.max(),freq='7D').strftime('%Y-%m-%d')
            idx = pd.MultiIndex.from_product([dates,data.model.unique()],names=['ref','model'])
            values = data.set_index(['ref','model']).select_dtypes(include='number')
            padded = values.reindex(idx,fill_value=0).reset_index()
            for m in metrics:
                if data[m].isna().all():
                    continue
                for row in compare(padded,pairs,m,season=season,target=target,delay=delay):
                    row['issues'] = data.ref.nunique()
                    rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/f'covid-frozen-{suffix}-uncertainty.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        jobs = {j['name']:j for j in read_jobs(ROOT)}
        for season,name in CASES:
            assert jobs[name]['seeds']==list(range(448,456))
            assert all(path.exists() for path in files(jobs[name],season,'archived',ROOT))
        todo = [i for i,(s,n) in enumerate(CASES) if not (DEST/f'{s}-{n}-summary.csv').exists()]
        print(len(CASES),'season and model combinations,',len(todo),'remaining')
        print(','.join(map(str,todo)))

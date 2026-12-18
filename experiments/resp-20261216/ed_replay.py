"""Does better detection of ED rises translate into better forecasts?

Primary contrast, averaged over the two learning rates within each season:
replace the ED correction by the 16-week local and pooled estimate for
five recent weeks, versus the fitted two-week correction. Keep admission
inputs fixed. Score direction on the SAME visible rises in both arms and
check ED WIS, peak timing and size, reversals and effects on admissions.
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
import torch

from chromantis.dataset.build import for_hub
from chromantis.experiment import fit
from chromantis.experiment.planner import read_jobs, replay_folder, seed_state
from fall import OUT, scores
from issue_uncertainty import compare
from refit import path_scores, weekly
from rise_alerts import adjust
from seasons import mixture
from strict import reference

ROOT = Path('data/experiments/rp16-ed-replay')
SOURCES = dict(flu=('flu-delays','{}.weekly.ed'),rsv=('rsv-paths','turn.{}.changes'),
               covid=('covid-turns','growth.{}.paths.changes'))
CASES = list(product(SOURCES,('2024-2025','2025-2026'),('base','slow')))
ARMS = ('fitted','raw','half16','two_weeks','blend','local16','half4')


def recipe(disease,rate):
    stem,pattern = SOURCES[disease]
    root = ROOT.with_name('rp16-'+stem)
    job = next(j for j in read_jobs(root) if j['name']==pattern.format(rate))
    assert len(job['seeds'])==8
    return root,job


def folder(case):
    return ROOT/'-'.join(case)


def variants(panel,eps,corrected):
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    ref = np.array([e['target_dates'][0] for e in eps],dtype='datetime64[D]')
    w = np.searchsorted(issued,ref-3)
    old = ref[:,None]-7*np.arange(5,0,-1)
    idx = np.searchsorted(days,old)
    np.testing.assert_array_equal(issued[w],ref-3)
    np.testing.assert_array_equal(days[idx],old)
    np.testing.assert_array_equal(panel['locations'],eps[0]['locations'])
    np.testing.assert_array_equal(panel['forecast_cutoff_utc'][w],[e['forecast_cutoff_utc'] for e in eps])
    tc = [list(panel['target_names']).index(k) for k in eps[0]['input_names']]
    options = dict(adjust(panel['asof_targets'][:,:,:,tc],issued,w,idx,days))
    raw = np.stack([np.where(e['available'][-5:],e['values'][-5:],np.nan) for e in eps])
    np.testing.assert_array_equal(options['raw'],raw)
    yield 'fitted',corrected
    for name in ARMS[1:]:
        m = 2 if name=='two_weeks' else 5
        y = options['half16' if name in ('two_weeks','blend') else name][:,-m:,1]
        np.testing.assert_array_equal(np.isfinite(y),np.isfinite(raw[:,-m:,1]))
        result = []
        for e,a in zip(corrected,y,strict=True):
            v = e['values'].copy()
            value = np.nan_to_num(a).clip(0,1)
            v[-m:,1] = (value+v[-m:,1])/2 if name=='blend' else value
            assert (v[~e['available']]==0).all() and not e['filled'].any()
            result.append(dict(e,values=v))
        yield name,result


def collect(case,j):
    torch.set_num_threads(1)
    disease,s,rate = case
    root,job = recipe(disease,rate)
    seed = job['seeds'][j]
    run,_,done = seed_state(root,job['scenario'],seed)
    assert done
    fold = run/f'eval_{s}'
    meta = json.loads((fold/'manifest.json').read_text())
    assert meta['scenario']==job['scenario'] and meta['held_out_season']==s and meta['seed']==seed
    assert meta['dataset_sha256']==fit.sha256(meta['dataset']) and meta['eval_members']==512
    p = fit.Problem.load(meta['problem'])
    assert meta['problem_sha256']==p.hash and set(meta['fold']['training_seasons'])==set(p.training_folds)-{s}
    p = replace(p,evaluation_inputs='archived')
    sc = fit.Scenario.from_string(job['scenario'])
    assert sc.reconstruction_labels and sc.save_samples and sc.correction_weeks==2 and sc.correction_ed
    assert p.input_names(sc.input_set)==p.targets and p.targets[1].startswith('nssp_')
    panel = fit.load(meta['dataset'])
    hub = p.target_hubs[0]
    eps = fit.forecast_labels(p,sc,fit.cv.score_episodes(panel,p,sc,s,hub))
    with (fold/'nowcaster.pkl').open('rb') as stream:
        corrected = pickle.load(stream).apply_batch(eps)
    model = fit.load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
    model = fit.ForecastSlice(model,p.future_indices(sc))
    prior = replay_folder(root,run,'archived')/fold.name/'corrected'/'forecasts.npz'
    dest = folder(case)/f's{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(prior) as archive,TemporaryDirectory() as tmp:
        for name,episodes in variants(for_hub(panel,hub),eps,corrected):
            if (dest/(name+'.npz')).exists():
                continue
            torch.manual_seed(seed+1000)
            fit.training.evaluate(model,episodes,512,'cpu',Path(tmp),keep_samples=True)
            path = Path(tmp)/'forecasts.npz'
            with np.load(path) as f:
                for k in ('target_dates','locations','target_names','truth','mask','quantile_levels'):
                    np.testing.assert_array_equal(f[k],archive[k])
                for k in ('available','filled','forecast_cutoff_utc'):
                    np.testing.assert_array_equal(f[k],archive[k+'_'+hub])
                assert not f['filled'].any() and np.isfinite(f['samples']).all()
                if name=='fitted':
                    # CPU kernels may differ across Longleaf nodes.
                    np.testing.assert_allclose(f['quantiles'][:,:,:,0],archive['quantiles'][:,:,:,0],rtol=1e-4,atol=1)
                    np.testing.assert_allclose(f['quantiles'][:,:,:,1],archive['quantiles'][:,:,:,1],rtol=1e-4,atol=1e-5)
            target = dest/(name+'.npz')
            target.with_suffix('.tmp').write_bytes(path.read_bytes())
            target.with_suffix('.tmp').replace(target)
            print(case,seed,name,flush=True)


def ensemble(case):
    disease,s,rate = case
    root,job = recipe(disease,rate)
    with np.load(reference(disease,s)) as f:
        fixed = dict(f)
    with np.load(root/'rises'/f'{s}-archived-{rate}'/'examples.npz') as prior:
        for k in ('dates','locations','targets','age','truth','mask'):
            np.testing.assert_array_equal(prior[k],fixed[k])
        fixed['past'] = prior['past']
    by_seed,rows,weeks,paths = [],[],[],[]
    for name in ARMS:
        draws,quantiles = [],[]
        info = dict(season=s,rate=rate,model=name)
        for seed in job['seeds']:
            with np.load(folder(case)/f's{seed}'/(name+'.npz')) as f:
                dates = f['target_dates'].astype('datetime64[D]')
                ids = np.searchsorted(dates[:,0],fixed['dates'][:,0])
                np.testing.assert_array_equal(dates[ids],fixed['dates'])
                np.testing.assert_array_equal(f['locations'],fixed['locations'])
                np.testing.assert_array_equal(f['target_names'],fixed['targets'])
                use = fixed['mask']
                assert f['mask'][ids][use].all()
                np.testing.assert_allclose(f['truth'][ids][use],fixed['truth'][use])
                x = f['samples'][ids]
                q = f['quantiles'][:,ids]
            x[:,:,:,0] = np.floor(x[:,:,:,0]+.5)
            x[:,:,:,1] = x[:,:,:,1].clip(0,.25 if disease=='flu' else 1.)
            draws.append(x)
            quantiles.append(q)
            z = path_scores(x,fixed,info)
            for c,target in enumerate(fixed['targets']):
                keep = fixed['mask'][:,:,c] & (fixed['locations']!='US')
                vals = q[:,:,:,c][:,keep].T
                if c==1:
                    vals = vals.clip(0,.25 if disease=='flu' else 1.)
                stat = scores(vals,fixed['truth'][:,:,c][keep],c==0)
                g = z[(z.location!='US')&(z.target==target)]
                by_seed.append(dict(**info,target=target,seed=seed,wis=stat.wis.mean(),
                                    direction_rps=g.direction_rps.mean(),peak_week_rps=g.peak_week_rps.mean()))
        q = mixture(np.stack(quantiles),fixed['targets'])
        r,w = weekly(q,fixed,info)
        rows.extend(r)
        weeks.extend(w)
        x = np.concatenate(draws,axis=1)
        assert x.shape==(len(fixed['dates']),4096,4,2,52)
        paths.append(path_scores(x,fixed,info))
        ids = np.random.default_rng(968).choice(4096,128,replace=False)
        np.savez_compressed(folder(case)/(name+'-examples.npz'),samples=x[:,ids],member=ids,
                            seeds=job['seeds'],q=q,**{k:fixed[k] for k in (
                                'dates','targets','mask','truth','locations','age','past')})
        del x,draws
        print(case,name,flush=True)
    pd.DataFrame(rows).to_csv(folder(case)/'weekly.csv',index=False)
    pd.DataFrame(by_seed).to_csv(folder(case)/'seeds.csv',index=False)
    pd.concat(weeks).to_csv(folder(case)/'issues.csv',index=False)
    tmp = folder(case)/'paths.tmp.csv.gz'
    pd.concat(paths).to_csv(tmp,index=False)
    tmp.replace(folder(case)/'paths.csv.gz')


def rank():
    def read(suffix):
        return pd.concat(pd.read_csv(folder(case)/suffix) for case in CASES)
    keys = ['season','target','rate']
    for suffix in ('weekly','seeds'):
        df = read(suffix+'.csv')
        assert df.groupby(keys+['group' if suffix=='weekly' else 'seed']).model.nunique().eq(len(ARMS)).all()
        df.to_csv(OUT/f'ed-replay-{suffix}.csv',index=False)
    tests,stats = [],[]
    pairs = [(k,'fitted') for k in ARMS[1:]]+[('half16','raw'),('half16','two_weeks')]
    def sensitivity(g,metrics,group,info):
        dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D').strftime('%Y-%m-%d')
        ix = pd.MultiIndex.from_product([dates,ARMS],names=['ref','model'])
        full = g.set_index(['ref','model']).reindex(ix,fill_value=0).reset_index()
        for metric in metrics:
            if g[metric].notna().all():
                tests.extend(compare(full,pairs,metric,group=group,**info))
    for key,g in read('issues.csv').groupby(keys):
        sensitivity(g,['wis','logwis'],'weekly',dict(zip(keys,key)))
    d = read('paths.csv.gz')
    assert not d.duplicated(keys+['ref','location','model']).any()
    by = d.groupby(keys+['ref','location'])
    assert by.model.nunique().eq(len(ARMS)).all() and by.rising.nunique().eq(1).all()
    for key,g in d.groupby(keys):
        info = dict(zip(keys,key))
        for group,select in [('states',g.location!='US'),('US',g.location=='US'),
                             ('rising',(g.location!='US')&g.rising)]:
            v = g[select]
            if v.empty:
                continue
            by = v.groupby('model')
            stats.append(by.mean(numeric_only=True).assign(n=by.size(),issues=by.ref.nunique(),
                         n_rising=by.rising.sum(),group=group,**info).reset_index())
            if group!='US':
                metrics = ['peak_week_rps','peak_wis','large_brier','reversal_brier']
                if group=='rising':
                    metrics += ['direction_rps','change_wis']
                by = v.groupby(['ref','model'])
                weeks = by[metrics].mean().assign(n=by.size()).reset_index()
                sensitivity(weeks,metrics,group,info)
    pd.concat(stats).to_csv(OUT/'ed-replay-paths.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'ed-replay-uncertainty.csv',index=False)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='collect':
        i,j = divmod(int(sys.argv[2]),8)
        collect(CASES[i],j)
    elif action=='ensemble':
        ensemble(CASES[int(sys.argv[2])])
    elif action=='rank':
        rank()
    elif action=='remaining':
        print(','.join(str(i) for i,c in enumerate(CASES) if not (folder(c)/'paths.csv.gz').exists()))
    else:
        todo = []
        for i,case in enumerate(CASES):
            root,job = recipe(case[0],case[2])
            assert (root/'rises'/f'{case[1]}-archived-{case[2]}'/'examples.npz').exists()
            for j,seed in enumerate(job['seeds']):
                if any(not (folder(case)/f's{seed}'/(arm+'.npz')).is_file() for arm in ARMS):
                    todo.append(8*i+j)
        print(8*len(CASES),'saved fold models,',len(todo),'remaining,',
              sum((folder(c)/'paths.csv.gz').exists() for c in CASES),'of',len(CASES),'ensembles scored')
        print(','.join(map(str,todo)))

"""Test whether to keep publishing the last COVID paths during reporting interruptions.

Hold out each complete test season. Stop both feeds including revisions for
one, three or six issues on the same otherwise current dates. Recreate the
seven-leaf gap trees from saved fitting rows and verify the original forecasts.
Primary alternative uses the last four-week growth forecast with both inputs
scaled in training, then one entire eight-week historical continuation per
draw. Compare with no scaling and with learned twelve-week paths. Average
losses over both learning rates. The seven real delayed issues of 2025–26
are one interruption and informed the design. Never use held-out donors.
"""
from dataclasses import replace
from itertools import product
import json
import pickle
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from extended import twelve
from fall import LEVELS, OUT
from frozen_reports import LAGS, bank, continue_paths, freeze, subset, windows
from issue_uncertainty import compare
from refit import path_scores, sampled_quantiles, weekly
from resp_trees import STEPS, STUDIES, rounded
from scale_confirm import P, RATES, ROOT as SCALE, SOURCE
from strict import reference
from trajectory import draw_bank, files, round_draws
import trees

ROOT = SCALE.with_name('rp16-covid-carry')
CASES = list(product(P.folds,range(4),RATES,['counts','ed']))
PREFIX = 'growth.{}.paths.changes.'
KEEP = ('states','US','h0','h1','h2','h3','later')


def base(s):
    with np.load(reference('covid',s)) as f:
        return {k:f[k] for k in ('locations','targets','age','dates','truth','mask')}


def prepare(s):
    study,name = STUDIES['covid']
    source = ROOT.with_name(study)
    job, = [j for j in read_jobs(source) if j['name']==name]
    scenario = trees.Scenario.from_string(job['scenario'])
    fold = files(job,s,'reported',source)[0].parents[1]
    meta = json.loads((fold/'manifest.json').read_text())
    assert meta['dataset_sha256']==trees.sha256(P.panel) and meta['held_out_season']==s
    assert set(meta['fold']['training_seasons'])==set(P.training_folds)-{s}
    with (fold/'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    raw = trees.cv.score_episodes(trees.load(P.panel),replace(P,evaluation_inputs='archived'),scenario,s,'covid')
    by_date = {str(e['target_dates'][0]):e for e in trees.forecast_labels(P,scenario,raw)}
    f = base(s)
    ep = [by_date[str(day)] for day in f['dates'][:,0]]
    np.testing.assert_array_equal(np.stack([e['available'][-1] for e in ep]),f['age']==0)
    ix = windows(f)
    assert len(ix)>15
    with np.load(SCALE/s/'test.npz') as saved:
        unit = saved['unit']
        x,b = trees.design(corrector.apply_batch(ep),unit)
        np.testing.assert_array_equal(x,saved['archived'])
        np.testing.assert_array_equal(b,saved['archived_anchor'])
    features,bases = [x],[b]
    for lag in LAGS:
        test = [freeze(ep[i-lag],ep[i],lag) for i in ix]
        z,a = trees.design(corrector.apply_batch(test),unit)
        assert (z[:,:,0,:,1]==lag).all()
        features.append(z)
        bases.append(a)
    ROOT.mkdir(exist_ok=True,parents=True)
    dest = ROOT/f'{s}-test.npz'
    np.savez(dest.with_suffix('.tmp.npz'),X=np.concatenate(features),anchor=np.concatenate(bases),ix=ix,unit=unit)
    dest.with_suffix('.tmp.npz').replace(dest)
    print(s,len(ix),'matched issues',flush=True)


def fit(i):
    s,bag,rate,target = CASES[i]
    counts = target=='counts'
    rows = SCALE/s/f'gaps-adjusted-smaller-{bag}.npz' if counts else SOURCE/f'covid-{s}'/f'outages-{bag}.npz'
    with np.load(rows) as train,np.load(ROOT/f'{s}-test.npz') as f:
        x,a = f['X'],f['anchor']
        steps = STEPS[:2] if counts else STEPS
        q = trees.predict(train['X'],train['level']-train['anchor'],train['weight'],x.reshape(-1,x.shape[-1]),
                          7,rate,(944 if counts else 864)+bag,steps,min_leaf=300 if counts else 100)
        q = q.reshape(len(steps),*a.shape,len(LEVELS))
        q = ((q+a[...,None]).clip(min=0)**4*f['unit'][...,None]).astype('float32')
        q = q[:,:,:,int(not counts)]
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
    dest = ROOT/f'pred-{i}.npz'
    np.savez_compressed(dest.with_suffix('.tmp.npz'),q=q)
    dest.with_suffix('.tmp.npz').replace(dest)


def trees_by_delay(s,f):
    def prediction(bag,rate,target):
        i = CASES.index((s,bag,rate,target))
        with np.load(ROOT/f'pred-{i}.npz') as z:
            return z['q'].astype(float)
    # Reproduce the original floating-point addition order in scale_confirm
    # and resp_trees respectively, to check all archived quantiles exactly.
    counts = sum(prediction(b,r,'counts')/8 for b,r in product(range(4),RATES)).mean(0)
    ed = sum(sum(prediction(b,r,'ed')/4 for b in range(4))/2 for r in RATES)
    short,long = ed[:2].mean(0),ed[2:].mean(0)
    long[...,:3] = np.minimum(long[...,:3],short[...,:3])
    long[...,-3:] = np.maximum(long[...,-3:],short[...,-3:])
    q = rounded(np.moveaxis(np.stack([counts,long],axis=2),-1,0))
    n = len(f['dates'])
    with np.load(SCALE/s/'archived-weekly.npz') as a,np.load(SOURCE/f'covid-{s}'/'archived-weekly.npz') as b:
        np.testing.assert_array_equal(q[:,:n,:,0],a['gaps-adjusted-smaller'][:,:,:,0])
        np.testing.assert_array_equal(q[:,:n,:,1],b['outages-7'][:,:,:,1])
    actual = f['age'][:,0,0]>0
    assert (f['age'][:,0]==f['age'][:,0,:1]).all()
    return dict(zip(map(str,LAGS),np.split(q[:,n:],len(LAGS),axis=1)),observed=q[:,:n][:,actual])


def paths(s,f,rate,length,scale):
    short = length=='four'
    study = ROOT.with_name('rp16-covid-'+('amplitude' if short else 'long-changes'))
    name = PREFIX.format(rate)+scale+('' if short else '-0')
    job, = [j for j in read_jobs(study) if j['name']==name]
    assert job['seeds']==list(range(536,544))
    x = draw_bank(files(job,s,'archived',study),f if short else twelve(f),'archived',continuous=True)
    if short:
        meta = json.loads((study/'experiment.json').read_text())
        assert trees.sha256(P.panel)==meta['dataset_sha256']
        ratios = bank(trees.load(P.panel),P,s,steps=8)
        x = continue_paths(x,ratios.astype(x.dtype))
    assert x.shape==(len(f['dates']),4096,12,2,52)
    return x


def evaluate(s):
    f = base(s)
    dates = twelve(f)['dates']
    q = trees_by_delay(s,f)
    ix = windows(f)
    stale = np.flatnonzero(f['age'][:,0,0]>0)
    assert len(stale)==(1 if s=='2024-2025' else 7)
    # January 2025 had an ED update despite late admissions. Keep it separate
    # from the seven-week interruption and from the simulated joint freezes.
    age = f['age'][stale,0,0]
    old = f['age'][stale-age,1]
    new = f['age'][stale,1]
    updates = ((new>=0)&((old<0)|(new<old+age[:,None]))).sum(1)
    pd.DataFrame(dict(issued=f['dates'][stale,0]-3,age=age,newer_ed_including_us=updates,
                      source=f['dates'][stale-age,0]-3)).to_csv(OUT/f'covid-carry-{s}-releases.csv',index=False)
    rows,weeks,stats = [],[],[]
    member = np.random.default_rng(968).choice(4096,128,replace=False)
    for rate,length,scale in product(('base','slow'),('four','twelve'),('joint','none')):
        name = length+'_'+scale
        x = paths(s,f,rate,length,scale)
        for delay,tree in q.items():
            observed = delay=='observed'
            target = stale if observed else ix
            lag = f['age'][stale,0,0] if observed else np.full(len(ix),int(delay))
            source = target-lag
            assert (source>=0).all() and (f['age'][source,0]==0).all() and lag.max()<=8
            test = subset(f,target)
            np.testing.assert_array_equal(dates[source[:,None],lag[:,None]+np.arange(4)],test['dates'])
            raw = np.stack([x[i,:,j:j+4] for i,j in zip(source,lag)])
            forecasts = {}
            if name=='four_joint':
                forecasts['tree'] = np.stack([match_quantiles(z.argsort(axis=0,kind='stable'),tree[:,i])
                                              for i,z in enumerate(raw)])
            forecasts[name] = round_draws(raw,'covid')
            if name=='four_joint':
                forecasts['equal'] = round_draws((forecasts['tree']+raw)/2,'covid')
                if observed:
                    np.savez_compressed(ROOT/f'{s}-{rate}-observed.npz',member=member,seeds=np.arange(536,544),
                        source=f['dates'][source,0],**{k:v[:,member] for k,v in forecasts.items()},**test)
            for model,z in forecasts.items():
                info = dict(season=s,rate=rate,delay=delay,model=model)
                quantiles = sampled_quantiles(z)
                if model=='tree':
                    np.testing.assert_array_equal(quantiles,tree)
                a,b = weekly(quantiles,test,info)
                rows.extend(r for r in a if r['group'] in KEEP)
                weeks.extend(b)
                paths_ = path_scores(z,test,info)
                by = paths_.assign(area=np.where(paths_.location=='US','US','states')).groupby(['ref','target','area'])
                stats.append(by.mean(numeric_only=True).assign(**info,n=by.size()).reset_index())
            del forecasts,raw,z
        del x
        print(s,rate,name,flush=True)
    return pd.DataFrame(rows),pd.concat(weeks),pd.concat(stats)


def rank():
    changes = []
    results = [evaluate(s) for s in P.folds]
    for label,parts in zip(('weekly','issues','paths'),zip(*results),strict=True):
        d = pd.concat(parts,ignore_index=True)
        d.to_csv(OUT/f'covid-carry-{label}.csv',index=False)
        if label=='weekly':
            continue
        if label=='paths':
            d = d[d.area=='states']
        metrics = ['wis','logwis'] if label=='issues' else ['peak_week_rps','peak_wis','reversal_brier','large_brier']
        for (s,t,delay),g in d.groupby(['season','target','delay']):
            by = g.groupby(['ref','model'])
            assert by.size().eq(2).all() and by.n.nunique().eq(1).all()
            if delay=='observed':
                continue
            means = by[['n',*metrics]].mean()
            dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
            full = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
            frame = means.reindex(full,fill_value=0).reset_index()
            assert frame.n.sum()==means.n.sum()
            pairs = [(m,'tree') for m in g.model.unique() if m!='tree']
            pairs += [('four_joint',m) for m in ['equal','four_none','twelve_joint','twelve_none']]
            for k in metrics:
                if means[k].isna().all():
                    continue
                changes.extend(compare(frame,pairs,k,season=s,target=t,delay=delay,active_issues=g.ref.nunique()))
    pd.DataFrame(changes).to_csv(OUT/'covid-carry-comparisons.csv',index=False)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare(P.folds[int(sys.argv[2])])
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(CASES)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print('COVID interruption tree fits',len(CASES),'remaining',len(todo))
        print(','.join(map(str,todo)))

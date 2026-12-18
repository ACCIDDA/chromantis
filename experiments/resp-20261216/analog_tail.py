"""Extend each sampled four-week COVID trajectory with one observed eight-week continuation.

Use the first four *predicted* weeks of a member to choose a training block.
No realized held-out week can enter its selection. One shared index supplies
the continuation for both targets, every state, DC and the direct US series.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import load
from chromantis.problem import Problem
from fall import LEVELS, OUT, scores
from trajectory import metrics

P = Problem.load('problems/us-covid-12week-coverage.json')
ROOT = Path('data/experiments/rp16-covid-extended/interruptions')
OFFSET = np.array([5.,.0005])[:,None]


def library(panel,season):
    dates = panel['dates'].astype('datetime64[D]')
    assert np.all(np.diff(dates).astype(int)==7)
    years = P.fold_labels(dates)
    ix = np.arange(len(dates)-11)[:,None]+np.arange(12)
    allowed = set(P.training_folds)-{season}
    ix = ix[np.isin(years[ix],list(allowed)).all(1)&(years[ix]==years[ix[:,:1]]).all(1)]
    assert season not in years[ix] and set(years[ix].ravel())==allowed
    c = [list(panel['target_names']).index(k) for k in P.targets]
    v = panel['targets'][:,:,c][ix].transpose(0,1,3,2)
    keep = np.isfinite(v).all((1,2,3))
    assert keep.sum()>=50 and panel['locations'][-1]=='US'
    return v[keep],dates[ix[keep,0]]


def features(x,day):
    # Do not use the US series twice. Use the cross-state average log level,
    # recent change, dispersion and fraction of states increasing.
    assert x.shape[1:]==(4,2,52)
    y = np.log(x[...,:-1]+OFFSET)
    level = y[:,2:].mean(1)
    delta = level-y[:,:2].mean(1)
    angle = day.astype('datetime64[D]').astype(int)*(2*np.pi/365.25)
    return np.column_stack((level.mean(2),delta.mean(2),delta.std(2),
                            (delta>0).mean(2),np.sin(angle),np.cos(angle)))


def extend(x,ref,bank,days):
    n = len(x)
    assert x.shape==(n,4,2,52) and bank.shape==(len(days),12,2,52)
    train = features(bank[:,:4],days)
    test = features(x,np.repeat(ref,n))
    dist = ((test[:,None]-train[None])/train.std(0).clip(min=1e-5))**2
    rng = np.random.default_rng([190613,int(ref.astype('datetime64[D]').astype(int))])
    u = rng.random(n)
    # Match only level and growth, add spatial pattern, then include seasonality.
    for name,d in [('uniform',np.zeros((n,len(days)))),('level',dist[:,:,:2].mean(-1)),
                   ('growth',dist[:,:,2:4].mean(-1)),('shape',dist[:,:,:8].mean(-1)),
                   ('calendar',dist[:,:,:8].mean(-1)+dist[:,:,8:].mean(-1))]:
        for width in ([1.] if name=='uniform' else [1.,.35]):
            w = np.exp(-(d-d.min(1,keepdims=True))/width)
            w /= w.sum(1,keepdims=True)
            idx = np.minimum((u[:,None]>w.cumsum(1)).sum(1),len(days)-1)
            donor = bank[idx]
            for anchor in (1,2):
                start = x[:,4-anchor:].mean(1,keepdims=True)
                denom = donor[:,4-anchor:4].mean(1,keepdims=True)
                ratio = (donor[:,4:]+OFFSET)/(denom+OFFSET)
                tail = start*ratio
                tail[:,:,0] = np.floor(tail[:,:,0]+.5)
                tail[:,:,1] = tail[:,:,1].clip(0,1)
                yield f'{name}_{width}_{anchor}',np.concatenate([x,tail],axis=1)


def evaluate(x,fixed,i,name):
    for c,target in enumerate(P.targets):
        ok = fixed['mask'][i,:,c].all(0)&(fixed['age'][i,0]==0)&(fixed['locations']!='US')
        if not ok.any():
            continue
        y = fixed['truth'][i,:,c].T[ok]
        draws = x[:,:,c].transpose(2,0,1)[ok]
        stats = metrics(draws,y,c==0)
        row = dict(ref=fixed['dates'][i,0],target=target,n=len(y),model=name,
                   **stats[['peak_week_rps','peak_wis','large_brier']].mean().to_dict())
        for start in [4,8]:
            z = np.quantile(draws[:,:,start:start+4],LEVELS,axis=1)
            sc = scores(z.reshape(len(LEVELS),-1).T,y[:,start:start+4].ravel(),c==0)
            row.update({f'{k}_{start+1}':sc[k].mean() for k in ['wis','logwis','bias','c90']})
        yield row


def pilot():
    panel = load(P.panel)
    rows = []
    for season in P.folds:
        bank,days = library(panel,season)
        for rate in ('base','slow'):
            def path(mode):
                return ROOT/f'{season}-growth.{rate}.paths.changes.{mode}'/'examples.npz'
            with np.load(path('block')) as f:
                fixed = dict(f)
            np.testing.assert_array_equal(panel['locations'],fixed['locations'])
            np.testing.assert_array_equal(fixed['targets'],P.targets)
            raw = dict(block=fixed['samples'])
            for mode in ('joint','weekly'):
                with np.load(path(mode)) as f:
                    for key in ('dates','mask','truth','age','member'):
                        np.testing.assert_array_equal(f[key],fixed[key])
                    raw[mode] = f['samples']
            assert raw['block'].shape[1]==128
            for i,ref in enumerate(fixed['dates'][:,0]):
                if not (fixed['mask'][i].all(0)&(fixed['age'][i,0]==0)).any():
                    continue
                candidates = {k:v[i] for k,v in raw.items()}
                candidates.update(extend(raw['block'][i,:,:4],ref,bank,days))
                for name,x in candidates.items():
                    for r in evaluate(x,fixed,i,name):
                        rows.append(dict(r,rate=rate,season=season))
    d = pd.DataFrame(rows)
    assert d.groupby(['season','target','rate','ref']).model.nunique().eq(d.model.nunique()).all()
    assert d.groupby(['season','target','rate','ref']).n.nunique().eq(1).all()
    d.to_csv(OUT/'covid-tail-pilot.csv',index=False)
    print(d.groupby(['season','target','model'])[['wis_9','peak_week_rps']].mean().unstack(['target','season']).round(4).to_string())


if __name__=='__main__':
    pilot()

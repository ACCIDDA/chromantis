"""Can similar six-week prefixes tell us when a local rise will slow down?"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from chromantis.dataset.episodes import episodes
from chromantis.experiment.provenance import sha256
from fall import LEVELS, OUT, WEIGHTS, loss, scale, scores
from seasons import CACHE, POP, PROBLEM, PAIRS
from strict import reference

DATA = Path('data/processed/panel-coverage-rsv.npz')
DEST = Path('data/experiments/rp16-paths')
CASES = [(d, s) for d in PAIRS for s in PROBLEM.folds]
TUNING = [(k, timed) for k in (32, 128) for timed in (False, True)]


def nearest(locs):
    coords = json.loads(Path('src/chromantis/model/state_coordinates.json').read_text())
    lat, lon = np.deg2rad([coords[l] for l in locs]).T
    dist = np.sin(np.subtract.outer(lat,lat)/2)**2 + np.outer(np.cos(lat),np.cos(lat))*np.sin(np.subtract.outer(lon,lon)/2)**2
    return dist.argsort(axis=1)[:,1:5]


def features(x, ref, neighbors):
    # x is [issue, six weeks, states]. Neighbors never supply a missing local prefix.
    a,b,c = (z.mean(1) for z in np.split(x,3,axis=1))
    slope = (c-b)/2
    nearby = slope[:,neighbors]
    n = np.isfinite(nearby).sum(2)
    avg = np.nansum(nearby,axis=2)/np.maximum(n,1)
    sd = np.sqrt(np.nansum((nearby-avg[:,:,None])**2,axis=2)/np.maximum(n,1))
    phase = 2*np.pi*ref.astype('datetime64[D]').astype(int)/365.25
    angle = np.broadcast_to(phase[:,None], a.shape)
    z = np.stack([x[:,-1], c, slope, slope-(b-a)/2, avg, sd, np.sin(angle), np.cos(angle)],2)
    z[n<2] = np.nan
    return z


def library(panel, signal, states, neighbors, unit, season):
    # All ten dates, including every input and future week, must be in ONE training season.
    dates = panel['dates'].astype('datetime64[D]')
    assert (np.diff(dates).astype(int)==7).all()
    labels = PROBLEM.fold_labels(dates)
    spans = np.arange(len(dates)-9)[:,None] + np.arange(10)
    allowed = set(PROBLEM.training_folds)-{season}
    keep = (labels[spans]==labels[spans[:,0],None]).all(1) & np.isin(labels[spans[:,0]],list(allowed))
    spans = spans[keep]
    assert season not in labels[spans] and set(labels[spans].ravel()) <= allowed
    raw = panel['targets'][:,states,list(panel['target_names']).index(signal)]
    z = np.log1p(raw/unit)
    f = features(z[spans[:,:6]],dates[spans[:,6]],neighbors)
    y = z[spans[:,6:]].transpose(0,2,1)
    i,l = np.nonzero(np.isfinite(f).all(2) & np.isfinite(y).all(2))
    return f[i,l], y[i,l], labels[spans[i,0]]


def local(x):
    return x[:,0,None]+x[:,2,None]*np.cumsum(.75**np.arange(4))


def candidates(x, y, test):
    # Distances are standardized on the library only. Use one set of member weights
    # for each complete four-week continuation before taking marginal quantiles.
    std = x.std(0).clip(min=.001)
    residual = y-local(x)
    q = local(test)[:,:,None] + np.quantile(residual,LEVELS,axis=0).T
    result = {'local':q}
    for k,timed in TUNING:
        result[k,timed] = np.empty_like(q)
    steps = y-x[:,0,None]
    for start in range(0,len(test),128):
        sl = slice(start,start+128)
        for timed in (False, True):
            cols = 8 if timed else 6
            a,b = (v[:,:cols]/std[:cols] for v in (test[sl],x))
            d = ((a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T).clip(min=0)
            for k in (32,128):
                ix = np.argpartition(d,k-1,axis=1)[:,:k]
                ds = np.take_along_axis(d,ix,1)
                w = np.exp(-ds/ds.mean(1,keepdims=True).clip(min=1e-8))
                for h in range(4):
                    values = steps[ix,h]
                    order = values.argsort(1)
                    v = np.take_along_axis(values,order,1)
                    p = np.take_along_axis(w,order,1).cumsum(1)
                    p /= p[:,[-1]]
                    j = (p[:,:,None] < LEVELS).sum(1)
                    result[k,timed][sl,h] = test[sl,0,None] + np.take_along_axis(v,j,1)
    return result


def tune(x, y, years):
    # Choose reliance separately for short and long leads on training seasons held
    # out of retrieval. One usable RSV season cannot identify out-of-season weights.
    if len(np.unique(years)) < 2:
        return None
    cost = np.zeros((2,len(TUNING),len(WEIGHTS)))
    for year in np.unique(years):
        keep = years!=year
        pred = candidates(x[keep],y[keep],x[~keep])
        for j,key in enumerate(TUNING):
            for b,w in enumerate(WEIGHTS):
                mix = (1-w)*pred['local']+w*pred[key]
                v = loss(mix.clip(min=0).reshape(-1,len(LEVELS)),y[~keep].ravel())
                cost[:,j,b] += v.reshape(-1,2,2).mean((0,2))
    return [(TUNING[i],WEIGHTS[j]) for i,j in (np.unravel_index(c.argmin(),c.shape) for c in cost)]


def inputs(disease,season):
    return reference(disease,season,'reported') if disease=='rsv' else CACHE/f'{disease}-{season}.npz'


def run(disease,season):
    spec = json.loads(Path('data/experiments/rp16-joint/experiment.json').read_text())
    assert sha256(DATA)==spec['dataset_sha256']
    panel = load(DATA)
    hub = 'flusight' if disease=='flu' else disease
    selected = for_hub(panel,hub)
    state = panel['locations']!='US'
    locs = panel['locations'][state]
    nbr = nearest(locs)
    rows = []
    with np.load(inputs(disease,season)) as old:
        np.testing.assert_array_equal(old['locations'],panel['locations'])
        dates = old['dates']
        ref = dates[:,0]
        for c,signal in enumerate(old['targets']):
            count = c==0
            unit = POP.loc[locs].to_numpy()/500000 if count else np.full(len(locs),.001)
            x,y,years = library(panel,signal,state,nbr,unit,season)
            chosen = tune(x,y,years)
            print(signal,season,len(x),np.unique(years),chosen,flush=True)
            channel = PROBLEM.targets.index(signal)
            for view in ('archived','reported'):
                eps = episodes(selected,PROBLEM,PROBLEM.targets,6,view,require_labels=False)
                byday = {np.datetime64(e['target_dates'][0]):e for e in eps}
                assert len(byday)==len(eps)
                hist = np.full((len(ref),6,len(locs)),np.nan)
                for r,day in enumerate(ref):
                    if day not in byday:
                        continue
                    e = byday[day]
                    assert np.datetime64(e['context_dates'][-1])+7==day
                    ok = e['available'][:,channel][:,state]
                    if view=='archived':
                        assert not e['filled'].any()
                    hist[r] = np.where(ok,e['values'][:,channel][:,state],np.nan)
                f = features(np.log1p(hist/unit),ref,nbr)
                valid = old['mask'][:,:,c,:][:,:,state]
                i,l = np.nonzero(np.isfinite(f).all(2)&valid.any(1))
                if not len(i):
                    raise ValueError(f'No complete histories for {signal} {view}')
                q = candidates(x,y,f[i,l])
                if chosen:
                    q['learned'] = np.concatenate([((1-w)*q['local']+w*q[key])[:,2*j:2*j+2]
                                                   for j,(key,w) in enumerate(chosen)],axis=1)
                sample,h = np.nonzero(valid[i,:,l])
                obs = old['truth'][:,:,c,:][:,:,state]
                truth = obs[i[sample],h,l[sample]]
                peak = dates.ravel()[np.where(valid,obs,-np.inf).reshape(-1,len(locs)).argmax(0)]
                near = abs((dates[i[sample],h]-peak[l[sample]]).astype(int))<=14
                predictions = {str(k):scale(np.expm1(v[sample,h].clip(min=0))*unit[l[sample],None],1.,count)
                               for k,v in q.items()}
                if view=='reported':
                    a,b = PAIRS[disease][:2]
                    for k in (a,b):
                        predictions[k] = old[k][:,:,:,c,:][:,:,:,state][:,i[sample],h,l[sample]].T
                    neural = scale((predictions[a]+predictions[b])/2,1.,count)
                    predictions['half'] = neural
                    if chosen:
                        predictions['quarter-path'] = scale(.75*neural+.25*predictions['learned'],1.,count)
                for name,v in predictions.items():
                    result = scores(v,truth,count)
                    for group,mask in dict(all=h>=0,near=h<2,later=h>=2,peak=near,late_peak=(h>=2)&near).items():
                        if not mask.any():
                            continue
                        rows.append(dict(target=signal,season=season,inputs=view,model=name,group=group,
                                         n=mask.sum(),eligible=valid.sum(),library=len(x),choice=str(chosen),
                                         **result[mask].mean().to_dict()))
    DEST.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(DEST/f'{disease}-{season}.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        run(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        df=pd.concat(pd.read_csv(DEST/f'{d}-{s}.csv') for d,s in CASES)
        df.to_csv(OUT/'paths.csv',index=False)
        print(df[(df.group=='later') & df.model.isin(['local','learned','half','quarter-path'])].pivot(
              index=['target','season','inputs','n'],columns='model',values='wis').round(5).to_string())
    else:
        for j,(d,s) in enumerate(CASES):
            assert inputs(d,s).is_file()
            print(j,d,s,'cached' if (DEST/f'{d}-{s}.csv').is_file() else 'pending')

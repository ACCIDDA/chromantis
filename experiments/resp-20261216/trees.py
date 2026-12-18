"""Seven-leaf change trees for four-week RSV and COVID forecasts.

Use simulated preliminary inputs from the fitting seasons and revised labels.
Pass the same fold's corrected reported episodes to forecast().
"""
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from chromantis.dataset import cv
from chromantis.dataset.reporting_error import ReportingErrors
from chromantis.evaluation.quantiles import LEVELS
from chromantis.experiment.fit import forecast_labels

STEPS = (140, 260, 520, 900)


def nearest(locs):
    coords = json.loads(Path('src/chromantis/model/state_coordinates.json').read_text())
    lat, lon = np.deg2rad([coords[l] for l in locs]).T
    dist = np.sin(np.subtract.outer(lat,lat)/2)**2 + np.outer(np.cos(lat),np.cos(lat))*np.sin(np.subtract.outer(lon,lon)/2)**2
    return dist.argsort(axis=1)[:,1:5]


def calendar_features(days):
    result = []
    for day in days:
        d = date.fromisoformat(str(day))
        year = d.year - int(d.month<7)
        first = date(year,11,1)
        thanksgiving = first + timedelta(days=(3-first.weekday())%7+21)
        angle = 2*np.pi*d.timetuple().tm_yday/365.25
        result.append([np.cos(angle),np.sin(angle),*[
            np.clip((d-holiday).days,-35,35) for holiday in
            (thanksgiving,date(year,12,25),date(year+1,1,1))]])
    return np.array(result)


def design(eps, unit):
    # One row per issue, horizon, target and location. Only historical values
    # and deterministic calendar features enter the predictors.
    locs = np.array(eps[0]['locations'])
    state = locs!='US'
    near = np.flatnonzero(state)[nearest(locs[state])]
    valid = np.stack([e['available'] for e in eps])
    v = np.stack([e['values'] for e in eps])
    x = np.where(valid,(v.clip(min=0)/unit)**.25,np.nan)
    age = np.where(valid.any(1),valid[:,::-1].argmax(1),x.shape[1])
    last = np.take_along_axis(x,(x.shape[1]-1-age.clip(max=x.shape[1]-1))[:,None],axis=1)[:,0]
    anchor = np.nan_to_num(last)
    growth = x[:,-1]-x[:,-3]
    neighbors = []
    for value in [last,growth]:
        local = value[:,:,near]
        n = np.isfinite(local).sum(-1)
        avg = np.nansum(local,axis=-1)/n.clip(min=1)
        z = np.full_like(value,np.nan)
        z[:,:,state] = np.where(n>0,avg,np.nan)
        neighbors.extend([z,value[:,:,~state]])
    prev = np.nan_to_num(x,nan=-1.)
    peak = prev.max(1)
    shape = [last,age,valid.sum(1),*x[:,-6:].transpose(1,0,2,3),
             last-x[:,-2],growth,last-x[:,-5],growth-x[:,-3]+x[:,-5],
             peak,peak-last,prev[:,::-1].argmax(1),last[:,::-1],growth[:,::-1],age[:,::-1],
             *neighbors, np.arange(2)[:,None],np.log(unit)]
    target = np.array([e['target_dates'] for e in eps])
    context = [e['context_dates'][-1] for e in eps]
    assert np.array_equal(target.astype('datetime64[D]'),np.array(context,dtype='datetime64[D]')[:,None]+7*np.arange(1,5))
    shape.extend(calendar_features(context).T[:,:,None,None])
    fields = [a[:,None] for a in np.broadcast_arrays(*shape)]
    fields.extend(calendar_features(target.ravel()).reshape(len(eps),4,-1).transpose(2,0,1)[:,:,:,None,None])
    fields.append(np.arange(4)[None,:,None,None])
    X = np.stack(np.broadcast_arrays(*fields),axis=-1).astype('float32')
    assert X.shape[:-1]==(len(eps),4,2,len(locs)) and not np.isinf(X).any()
    return X, np.broadcast_to(anchor[:,None],X.shape[:-1])


def training(panel, season, problem, scenario, seed):
    full = cv.fold(panel,problem,scenario,season)
    keep = np.isin(cv.week_roles(panel['dates'],problem,scenario,season),['fit','validation'])
    allowed = set(panel['dates'][keep].astype(str))
    indices = [list(panel['target_names']).index(t) for t in problem.targets]
    unit = np.nanquantile(panel['targets'][keep][:,:,indices],.95,axis=0).T
    unit = np.maximum(unit,np.array([1.,.001])[:,None])
    assert np.isfinite(unit).all()
    bank = ReportingErrors(panel,problem,scenario,season,keep)
    train = forecast_labels(problem,scenario,full.train)
    folds = cv.training_seasons(problem,scenario,season)
    labels = np.stack([e['target_values'] for e in train])
    mask = np.stack([e['target_available'] for e in train]).astype(bool)
    for e in train:
        assert all(d in allowed for d,ok in zip(e['target_dates'],e['target_available']) if ok.any())
        assert all(d in allowed for d,ok in zip(e['context_dates'],e['available']) if ok.any())
    years = np.array([folds.index(cv.season(e['context_dates'][-1])) for e in train])
    for bag in range(len(folds)+1):
        simulated = bank.batch(train,np.random.default_rng(seed+bag))
        X,base = design(simulated,unit)
        # Include one equally weighted fit and one double-weight fit per training season.
        w = np.broadcast_to((1.+(years==bag-1))[:,None,None,None],mask.shape)[mask]
        yield bag,unit,dict(X=X[mask],anchor=base[mask],level=((labels/unit)**.25)[mask],weight=w/w.mean())


def predict(X,y,w,Z,leaves,lr,seed,steps=STEPS,*,min_leaf=100):
    predictions = []
    for q in LEVELS:
        tree = HistGradientBoostingRegressor(loss='quantile',quantile=float(q),learning_rate=lr,
            max_leaf_nodes=leaves,min_samples_leaf=min_leaf,max_iter=max(steps),early_stopping=False,
            random_state=seed).fit(X,y,sample_weight=w)
        predictions.append(np.stack([v for i,v in enumerate(tree.staged_predict(Z),1) if i in steps]))
    # Rearrange crossing quantiles before inversion.
    return np.sort(np.stack(predictions,axis=-1),axis=-1)


def rounded(q):
    assert q.ndim==5 and q.shape[-2]==2  # quantile, issue, horizon, target, location
    z = q.copy()
    z[:,:,:,0] = np.floor(z[:,:,:,0]+.5)
    z[:,:,:,1] = z[:,:,:,1].clip(0,1)
    return z


def forecast(panel, season, problem, scenario, corrected_episodes, seed=864):
    """Return quantiles by issue, horizon, target and location, in the original units."""
    total = 0.
    count = 0
    for bag, unit, data in training(panel, season, problem, scenario, seed):
        z, base = design(corrected_episodes, unit)
        x = data['X']
        y = data['level'] - data['anchor']
        for rate in (.04, .10):
            q = predict(x, y, data['weight'], z.reshape(-1, x.shape[1]), 7, rate, seed+bag)
            q = q.reshape(len(STEPS), *base.shape, len(LEVELS))
            values = (q + base[..., None]).clip(min=0)**4 * unit[..., None]
            total += values.astype('float32').astype(float)
            count += 1
    short, long = (a.mean(axis=0) for a in np.split(total/count, 2))
    # Use the longer fits for ED, retaining the wider outer 5% on each side.
    z = short.copy()
    z[:, :, 1] = long[:, :, 1]
    z[:, :, 1, :, :3] = np.minimum(z[:, :, 1, :, :3], short[:, :, 1, :, :3])
    z[:, :, 1, :, -3:] = np.maximum(z[:, :, 1, :, -3:], short[:, :, 1, :, -3:])
    return rounded(np.moveaxis(z, -1, 0))

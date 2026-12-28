"""Seven-leaf change trees for four-week RSV and COVID forecasts.

Use simulated preliminary inputs from the fitting seasons and revised labels.
Fit once on 2022-23 through 2025-26 and reuse the same trees every week.
"""
from datetime import date, timedelta
import json
import pickle
import sys

from chromantis.dataset.build import load, for_hub
from chromantis.dataset.episodes import episodes
from chromantis.experiment.fit import fit_corrector
from chromantis.problem import Problem
from chromantis.model.scenario import Scenario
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


ROOT = Path('data/production-fits/ed-trees-1226')
RATES = (.04, .10)
SEED = 864
SEASON = '2026-2027'


def settings(disease):
    problem = Problem.load(f'problems/us-{disease}-production-coverage.json')
    scenario = Scenario.from_string(json.loads(Path('production/releases/ed-trees.json').read_text())[disease])
    return problem, scenario


def prepare(disease):
    problem, scenario = settings(disease)
    panel = load(problem.panel)
    assert list(cv.training_seasons(problem, scenario, SEASON)) == [f'{y}-{y+1}' for y in range(2022, 2026)]
    if disease == 'rsv':
        channel = list(panel['target_names']).index(problem.targets[0])
        assert not np.isfinite(panel['targets'][panel['dates'] < np.datetime64('2024-11-02'), :, channel]).any()
    root = ROOT / disease
    root.mkdir(parents=True, exist_ok=True)
    keep = np.isin(cv.week_roles(panel['dates'], problem, scenario, SEASON), ['fit', 'validation'])
    bank = ReportingErrors(panel, problem, scenario, SEASON, keep)
    train = cv.fold(panel, problem, scenario, SEASON, inputs='scheduled_final').train
    corrector = fit_corrector(train, bank, problem, scenario, SEED)
    for bag, unit, data in training(panel, SEASON, problem, scenario, SEED):
        np.savez(root / f'fit-{bag}.npz', **data)
        print(disease, bag, len(data['X']), flush=True)
    assert bag == 4
    with (root / 'context.pkl').open('wb') as f:
        pickle.dump((corrector, unit, panel['locations']), f)


def fit(index):
    disease = ['covid','rsv'][index // 10]
    bag, rate = divmod(index % 10, 2)
    root = ROOT / disease
    path = root / f'trees-{bag}-{rate}.pkl'
    with np.load(root / f'fit-{bag}.npz') as data, path.with_suffix('.tmp').open('wb') as f:
        x, y, w = data['X'], data['level'] - data['anchor'], data['weight']
        for q in LEVELS:
            tree = HistGradientBoostingRegressor(loss='quantile', quantile=float(q), learning_rate=RATES[rate],
                max_leaf_nodes=7, min_samples_leaf=100, max_iter=max(STEPS), early_stopping=False,
                random_state=SEED+bag).fit(x, y, sample_weight=w)
            pickle.dump(tree, f)
            print(disease, bag, RATES[rate], q, flush=True)
    path.with_suffix('.tmp').replace(path)


def forecast(disease, dataset, issuance):
    problem, scenario = settings(disease)
    root = ROOT / disease
    with (root / 'context.pkl').open('rb') as f:
        corrector, unit, locations = pickle.load(f)
    panel = for_hub(load(dataset), disease)
    eps = episodes(panel, problem, problem.targets, scenario.lookback, 'reported', require_labels=False)
    e, = [ep for ep in eps if ep['issuance'] == issuance]
    np.testing.assert_array_equal(e['locations'], locations)
    assert not e['target_available'].any()
    x, base = design(corrector.apply_batch([e]), unit)
    x = x.reshape(-1, x.shape[-1])
    total = 0.
    for bag in range(5):
        for rate in range(2):
            with (root / f'trees-{bag}-{rate}.pkl').open('rb') as f:
                forecasts = []
                for _ in LEVELS:
                    tree = pickle.load(f)
                    forecasts.append(np.stack([v for i,v in enumerate(tree.staged_predict(x),1) if i in STEPS]))
            q = np.sort(np.stack(forecasts, axis=-1), axis=-1).reshape(len(STEPS), *base.shape, len(LEVELS))
            total += ((q + base[..., None]).clip(min=0)**4 * unit[..., None]).astype('float32').astype(float)
    # Retain the wider outer tails of the short and long fits.
    short, long = [a.mean(axis=0) for a in np.split(total[:,0,:,1]/10, 2)]
    long[..., :3] = np.minimum(long[..., :3], short[..., :3])
    long[..., -3:] = np.maximum(long[..., -3:], short[..., -3:])
    return locations, long.clip(0,1)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        for disease in ('covid', 'rsv'):
            prepare(disease)
    elif sys.argv[1] == 'fit':
        fit(int(sys.argv[2]))
    else:
        raise SystemExit('Use prepare or fit INDEX')

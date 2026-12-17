"""Four-season flu change trees and path-preserving recalibration on the frozen fall dates."""
from itertools import product
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from chromantis.dataset.build import load
from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from coupling import alternatives
from fall import LEVELS, ROOT as LIVE
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from refit import reference_draws, summarize_paths, weekly, write_scores
from trees import PANEL, S, STEPS, design, predict, training

ROOT = Path('data/experiments/rp16-fall-trees')
P = Problem.load('problems/us-flu-production-coverage.json')
JOBS = list(product(range(1+len(P.training_folds)),[.04,.10]))


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    release = json.loads((LIVE/'holidays'/'release.json').read_text())
    source = Path(release['recipes']['Bq.exact.levels'][0]['checkpoint'])
    meta = json.loads((source/'manifest.json').read_text())
    assert meta['seed']==42 and meta['held_out_season']==SEASON and meta['dataset_sha256']==sha256(PANEL)
    assert meta['scenario']==S.scenario_string and meta['fold']['training_seasons']==list(P.training_folds)
    assert len(P.training_folds)==4 and SEASON not in P.training_folds
    with (source/'nowcaster.pkl').open('rb') as f:
        corrector = pickle.load(f)
    for bag,unit,data in training(load(PANEL),SEASON,P):
        np.savez(ROOT/f'train-{bag}.npz',**data)
        print(bag,data['X'].shape,flush=True)
    assert bag==4
    eps = snapshots('flu')
    assert eps[0]['target_names']==eps[0]['input_names']==P.targets
    X,anchor = design(corrector.apply_batch(eps),unit)
    np.savez(ROOT/'test.tmp.npz',X=X,anchor=anchor,unit=unit,locations=eps[0]['locations'],
             dates=np.array([e['target_dates'] for e in eps],dtype='datetime64[D]'),targets=P.targets)
    (ROOT/'test.tmp.npz').replace(ROOT/'test.npz')


def fit(index):
    bag,rate = JOBS[index]
    with np.load(ROOT/f'train-{bag}.npz') as train, np.load(ROOT/'test.npz') as test:
        x = train['X']
        z = test['X'].reshape(-1,x.shape[1])
        q = predict(x,train['level']-train['anchor'],train['weight'],z,7,rate,552+bag)
        anchor = test['anchor']
        q = q.reshape(len(STEPS),*anchor.shape,len(LEVELS))
        q = (q+anchor[...,None]).clip(min=0)**4 * test['unit'][...,None]
        q = q[[STEPS.index(k) for k in (140,260)]].mean(0)
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        np.savez_compressed(ROOT/f'pred-{index}.tmp.npz',q=q,bag=bag,rate=rate)
        (ROOT/f'pred-{index}.tmp.npz').replace(ROOT/f'pred-{index}.npz')
        print(index,bag,rate,q.shape)


def tree_quantiles(fixed):
    values = []
    with np.load(ROOT/'test.npz') as test:
        for key in ['dates','locations','targets']:
            np.testing.assert_array_equal(test[key],fixed[key])
    for index,(bag,rate) in enumerate(JOBS):
        with np.load(ROOT/f'pred-{index}.npz') as f:
            assert f['bag']==bag and f['rate']==rate
            values.append(f['q'])
    return np.mean(values,axis=0)


def rank():
    with np.load(benchmark('flu','archived')) as f:
        fixed = dict(f)
    base = ['b7','holidays','half','submitted','flusight']
    models = {k:fixed[k] for k in base}
    q = tree_quantiles(fixed)
    direct = np.moveaxis(q,-1,0).copy()
    direct[:,:,:,0] = np.floor(direct[:,:,:,0]+.5)
    direct[:,:,:,1] = direct[:,:,:,1].clip(0,.25)
    models['tree'] = direct
    draws = reference_draws('flu','archived',fixed)
    # Compare empirical weekly quantiles from the same members before and after
    # the monotone map. The released holiday forecast mixes seed quantiles.
    variants = {'neural':[], 'tree':[], 'gaps':[], 'half':[]}
    for i,x in enumerate(draws):
        fresh = (fixed['age'][i]==0).all(0)
        for name,y in alternatives(x,q[i],fresh):
            if name in variants:
                variants[name].append(y)
    del draws
    rows,issues,paths = [],[],[]
    for kind in list(variants):
        name = 'sample-'+kind
        y = np.stack(variants.pop(kind))
        paths.append(summarize_paths(y,ROOT/'fall'/name,'flu','archived',fixed,name,list(range(42,58))))
        z = np.quantile(y,LEVELS,axis=1)
        z[:,:,:,0] = np.floor(z[:,:,:,0]+.5)
        models[name] = z
        del y
    for name,q in models.items():
        r,w = weekly(q,fixed,dict(inputs='archived',model=name))
        rows.extend(r)
        issues.extend(w)
    pairs = [(name,ref) for name in models if name not in base for ref in base+['tree','sample-neural'] if ref!=name]
    write_scores(ROOT,rows,issues,paths,pairs)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare()
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'four-season flu tree fits of 23 quantiles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

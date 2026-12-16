"""Replay the fall fitting weeks with frozen releases. Keep final optimizer losses separate."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.build import load, for_hub
from chromantis.dataset.episodes import episodes
from chromantis.evaluation.ensembles import combine
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.provenance import sha256
from chromantis.experiment.training import evaluate
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from score import ROOT, LEVELS

OUT=ROOT/'fit-window'
MODELS='covid flusight rsv b7 holidays national neighbors shifted'.split()
DAYS=[str((d-pd.Timedelta(weeks=52*i)).date()) for i in range(4,0,-1)
      for d in pd.date_range('2026-10-14',periods=9,freq='7D')]
# All issues are in Oct–Dec. 52-week shifts preserve weekday and horizon alignment.
def release(k):
    return json.loads((ROOT/k/'release.json').read_text())

def jobs(k):
    return [(k,name,i,entry) for name,group in release(k)['recipes'].items() for i,entry in enumerate(group)]

def output(task):
    k,name,i,_=task
    return OUT/k/f'{name}-{i}.npz'

@lru_cache(maxsize=1)
def panel(path,digest,hub):
    assert sha256(path)==digest
    return for_hub(load(path),hub)

@lru_cache(maxsize=2)
def histories(k,scenario,path,digest):
    spec=release(k)
    problem=Problem.load(spec['problem'])
    s=Scenario.from_string(scenario)
    p=panel(path,digest,spec['hub'])
    eps=episodes(p,problem,problem.input_names(s.input_set),s.lookback,'reported',
                 problem.covariate_names(s.covariate_set),horizons=problem.horizons,require_labels=False)
    eps=[e for e in eps if e['issuance'] in DAYS]
    assert [e['issuance'] for e in eps]==DAYS
    channels=[i for i,t in enumerate(problem.target_signals) if t.hub==spec['hub']]
    assert [problem.target_signals[i].unit for i in channels]==['count','proportion']
    return spec,problem,s,eps,channels

def replay(task):
    k,name,i,entry=task
    dest=output(task)
    if dest.exists():return
    root=Path(entry['checkpoint'])
    meta=json.loads((root/'manifest.json').read_text())
    assert sha256(root/'model.pt')==entry['sha256']
    spec,problem,s,eps,channels=histories(k,meta['scenario'],meta['dataset'],meta['dataset_sha256'])
    assert meta['problem_sha256']==problem.hash
    assert spec['view']==s.forecast_view=='corrected'
    strength=spec.get('correction_strength',1.)
    with (root/'nowcaster.pkl').open('rb') as f: corrector=pickle.load(f)
    corrector.strength*=strength[name] if isinstance(strength,dict) else strength
    import copy
    eps=corrector.apply_batch(copy.deepcopy(eps))
    model=load_model(torch.load(root/'model.pt',map_location='cpu',weights_only=False))
    if s.reconstruction_labels:model=ForecastSlice(model,problem.future_indices(s))
    torch.manual_seed(meta['seed']+1000)
    with tempfile.TemporaryDirectory() as tmp:
        evaluate(model,eps,512,'cpu',Path(tmp))
        with np.load(Path(tmp)/'forecasts.npz') as f:
            q=np.take(f['quantiles'],channels,axis=3)
            assert q.shape==(23,36,4,2,52) and np.isfinite(q).all()
            r,=[r for r in meta['records'] if r['phase']=='refit' and r['channels']==channels]
            np.savez(dest,q=q,loss=r['history'][-1]['loss'],seed=meta['seed'],epochs=len(r['history']),
                dates=f['target_dates'],locs=f['locations'],truth=np.take(f['truth'],channels,axis=2),
                mask=np.take(f['mask'],channels,axis=2),fills=f['filled'].sum())
    print(k,name,i,flush=True)

def pool_week(job):
    k,w=job
    x=np.load(OUT/k/'members.npy',mmap_mode='r')
    q=np.stack([combine([dict(values=x[:,:,w,: ,j:j+1,:],channels=[0])],0,'mixture') for j in range(2)],axis=2)
    q[:,:,0]=np.floor(q[:,:,0]+.5)
    if release(k)['hub']=='flusight': q[:,:,1]=np.minimum(.25,q[:,:,1])
    return q

def aggregate():
    losses=[]
    with ProcessPoolExecutor(10) as pool:
        for k in MODELS:
            members=[]
            for task in jobs(k):
                with np.load(output(task)) as f:
                    if not members:
                        base={key:f[key] for key in ['truth','mask','locs','dates']}
                    else:
                        for key,v in base.items(): np.testing.assert_array_equal(f[key],v)
                    members.append(f['q'])
                    losses.append(dict(model=k,recipe=task[1],seed=int(f['seed']),epoch=int(f['epochs']),
                                       loss=float(f['loss']),filled_context_cells=int(f['fills'])))
            path=OUT/k/'members.npy'
            np.save(path,np.stack(members))
            del members
            q=np.stack(list(pool.map(pool_week,[(k,w) for w in range(36)])),axis=1)
            path.unlink()
            np.savez_compressed(OUT/(k+'.npz'),q=q,days=DAYS,**base)
            print(k,q.shape,flush=True)
    pd.DataFrame(losses).to_csv(OUT/'losses.csv',index=False)

if __name__=='__main__':
    cmd=sys.argv[1]
    torch.set_num_threads(1)
    if cmd in ['status','plan']:
        for k in MODELS:
            jj=jobs(k)
            print(k,len(jj),sum(output(j).exists() for j in jj),'complete',len(DAYS),'weeks')
    elif cmd=='replay':
        for k in MODELS:(OUT/k).mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
            list(pool.map(replay,[j for k in MODELS for j in jobs(k)],chunksize=3))
    elif cmd=='aggregate':aggregate()
    else:raise ValueError(cmd)

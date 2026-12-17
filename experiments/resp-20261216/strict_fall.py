"""Replay the same Nov 11 checkpoints with Wednesday or Thursday morning Hub reports."""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from fall import ROOT, OUT, LEVELS, KEYS, scale, scores, live
from fall_inputs import CACHE, thursday
from matched import GEO
from seasons import read_model

THURSDAY = os.environ.get('THURSDAY')=='1'
STUDY = 'thursday-fall' if THURSDAY else 'strict-fall'
DEST = Path('data/experiments')/f'rp16-{STUDY}'
PAIRS = dict(covid='national',rsv='neighbors')
DAY = '2026-11-11'
REF = '2026-11-14'


def release(key):
    return json.loads((ROOT/key/'release.json').read_text())


def batches():
    for key in [*PAIRS,*PAIRS.values()]:
        spec = release(key)
        assert spec['view']=='corrected' and spec['rule']=='mixture'
        assert len(set(map(len,spec['recipes'].values())))==1
        for name,records in spec['recipes'].items():
            for i in range(0,len(records),10):
                yield key,name,records[i:i+10]


def folder(key,name,entry):
    return DEST/key/name/Path(entry['checkpoint']).parents[1].name


def collect(key,name,records):
    import torch
    from chromantis.experiment.fit import ForecastSlice
    from chromantis.experiment.training import evaluate
    from chromantis.model.network import load_model

    spec = release(key)
    problem = Problem.load(spec['problem'])
    audit = pd.read_csv(OUT/'fall-inputs.csv')
    audit = audit[(audit.disease==spec['hub'])&(audit.issue==DAY)]
    assert len(audit)==2 and audit.dataset_sha256.nunique()==1
    file = Path('data/operational-20261111/processed')/audit.dataset.iloc[0]
    assert sha256(file)==audit.dataset_sha256.iloc[0]
    panel = for_hub(load(file),spec['hub'])
    for entry in records:
        cp = Path(entry['checkpoint'])
        dest = folder(key,name,entry)
        if (dest/'complete.json').is_file():
            continue
        meta = json.loads((cp/'manifest.json').read_text())
        assert meta['problem_sha256']==problem.hash and sha256(cp/'model.pt')==entry['sha256']
        assert dest.name==f"s{meta['seed']}"
        previous = ROOT/key/DAY/name/dest.name
        old = json.loads((previous/'operational-manifest.json').read_text())
        assert (old['operational_dataset_sha256']==audit.dataset_sha256.iloc[0] and
                old['checkpoint_sha256']==entry['sha256'] and old['forecast_hub']==spec['hub'])
        s = Scenario.from_string(meta['scenario'])
        ep, = [e for e in episodes(panel,problem,problem.input_names(s.input_set),s.lookback,'archived',
                                 problem.covariate_names(s.covariate_set),require_labels=False) if e['issuance']==DAY]
        assert not ep['filled'].any() and not ep['target_available'].any()
        assert ep['forecast_cutoff_utc']==audit.cutoff_utc.iloc[0]
        with np.load(previous/'forecasts.npz') as f:
            np.testing.assert_array_equal(f['input_names'],ep['input_names'])
            np.testing.assert_array_equal(f['target_dates'][0],ep['target_dates'])
            np.testing.assert_array_equal(f['locations'],ep['locations'])
            assert not (ep['available'] & ~f['available'][0]).any()
            if 'covariates' in ep:
                assert not ep['covariates_filled'].any()
        if THURSDAY:
            ep = thursday(ep)
        with (cp/'nowcaster.pkl').open('rb') as stream:
            corrector = pickle.load(stream)
        corrector.strength *= old['correction_strength']
        eps = corrector.apply_batch([ep])
        model = load_model(torch.load(cp/'model.pt',map_location='cpu',weights_only=False))
        if s.reconstruction_labels:
            model = ForecastSlice(model,problem.future_indices(s))
        dest.mkdir(exist_ok=True,parents=True)
        torch.manual_seed(meta['seed']+1000)
        evaluate(model,eps,old['members'],'cpu',dest,keep_samples=True)
        (dest/'complete.json').write_text(json.dumps(dict(checkpoint=entry['sha256'],dataset=old['operational_dataset_sha256'],
              morning_reports=sha256(CACHE/'nov12.npz') if THURSDAY else None,
              cutoff=ep['forecast_cutoff_utc'],seed=meta['seed'],correction_strength=old['correction_strength'])))
        print(dest,flush=True)


def replacement(key):
    hub = release(key)['hub']
    paths = [folder(k,name,e)/'forecasts.npz' for k,name,records in batches() if k==key for e in records]
    assert len(paths)==len(set(paths)) and all((p.parent/'complete.json').is_file() for p in paths)
    with np.load(paths[0]) as f:
        locs = f['locations']
        dates = f['target_dates'][0]
    np.testing.assert_array_equal(dates.astype('datetime64[D]'),np.datetime64(REF)+np.arange(4)*7)
    q = read_model(paths,np.array([np.datetime64(REF)]),locs,[f'nhsn_{hub}_admissions',f'nssp_{hub}_proportion'])
    index = pd.MultiIndex.from_product([[REF],dates,GEO.loc[locs],[f'wk inc {hub} hosp',f'wk inc {hub} prop ed visits']],names=KEYS)
    return pd.DataFrame(q[:,0].transpose(1,3,2,0).reshape(len(index),-1),index=index,columns=LEVELS)


def rank():
    rows = []
    for hub,new in PAIRS.items():
        q,obs = live(hub)
        common = q['submitted'].index
        f = common.to_frame(index=False).merge(obs,on=KEYS[1:],validate='m:1').dropna()
        f = f[f.location!='US'].copy()
        for view in ['as_replayed','thursday' if THURSDAY else 'archived']:
            if view!='as_replayed':
                for k in (hub,new):
                    r = replacement(k)
                    assert r.index.isin(common).all() and r.shape==(416,23)
                    q[k].loc[r.index,LEVELS] = r
                    r.to_csv(DEST/f'{k}.csv')
            for target,g in f.groupby('target'):
                ix = pd.MultiIndex.from_frame(g[KEYS])
                count = target.endswith('hosp')
                y = g.observation.to_numpy()
                estimates = {k:q[k].loc[ix,LEVELS].to_numpy(float) for k in [hub,new,'submitted']}
                estimates['half'] = scale((estimates[hub]+estimates[new])/2,1.,count)
                affected = g.reference_date.to_numpy()==REF
                for name,z in estimates.items():
                    stat = scores(z,y,count)
                    for period,mask in [('all',np.ones(len(g),bool)),('Nov11',affected),('omitNov11',~affected)]:
                        rows.append(dict(hub=hub,target=target,inputs=view,model=name,period=period,
                                         n=mask.sum(),**stat[mask].mean().to_dict()))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/f'{STUDY}.csv',index=False)
    print(data.query("period=='all'").pivot(index=['target','n','inputs'],columns='model',values='wis').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*list(batches())[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = []
        tasks = list(batches())
        for i,(key,name,records) in enumerate(tasks):
            if any(not (folder(key,name,e)/'complete.json').is_file() for e in records):
                todo.append(i)
            elif THURSDAY:
                for entry in records:
                    record = json.loads((folder(key,name,entry)/'complete.json').read_text())
                    assert record['morning_reports']==sha256(CACHE/'nov12.npz')
        print(len(tasks),'batches,',len(todo),'remaining')
        print(','.join(map(str,todo)))

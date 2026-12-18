"""Fix complete, unscored research forecasts using only the December 16 data snapshot."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.planner import read_jobs
from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from fall import OUT, ROOT, LEVELS
from fall_inputs import REFERENCE
from issue_uncertainty import compare
from refit import load_fit, predict, sampled_quantiles

DATA = Path('data/experiments')
ISSUE = '2026-12-16'
# Keep one native joint model per disease and the matched flu fit without the new offsets.
MODELS = {'rp16-flu-refit':'base.weekly.ed', 'rp16-flu-holiday-refit':'base.weekly.ed',
          'rp16-rsv-refit':'base.near.original','rp16-covid-refit':'growth.base.paths.changes.admissions'}


def snapshot(disease):
    hub = 'flusight' if disease=='flu' else disease
    record, = (ROOT/REFERENCE[disease]/ISSUE).glob('*/s42/operational-manifest.json')
    m = json.loads(record.read_text())
    assert m['issuance']==ISSUE and m['forecast_hub']==hub and not m['future_labels_used']
    path = Path(m['operational_dataset'])
    assert path.parent==Path('data/operational-20261216/processed').resolve()
    digest = sha256(path)
    assert digest==m['operational_dataset_sha256']
    problem = Problem.load(DATA/f'rp16-{disease}-refit'/'problem.json')
    panel = for_hub(load(path),hub)
    ep, = [e for e in episodes(panel,problem,problem.targets,12,'archived',require_labels=False)
           if e['issuance']==ISSUE]
    assert not ep['target_available'].any() and not ep['target_values'].any() and not ep['filled'].any()
    with np.load(record.parent/'forecasts.npz') as z:
        assert ep['forecast_cutoff_utc']==z['forecast_cutoff_utc'][0]=='2026-12-17T04:00:00Z'
        np.testing.assert_array_equal(ep['locations'],z['locations'])
        np.testing.assert_array_equal(ep['target_dates'],z['target_dates'][0])
        ix = [list(z['input_names']).index(k) for k in problem.targets]
        assert not (ep['available'] & ~np.take(z['available'][0],ix,axis=1)).any()
    return ep,digest


def paired_fall():
    frames = []
    for study,arm in zip(list(MODELS)[:2],['calendar','offsets']):
        df = pd.read_csv(OUT/f'{study}-issues.csv')
        keep = [f'draws.{r}.weekly.{mask}' for r in ('base','slow') for mask in ('ed','both')]
        by = df[df.model.isin(keep)].groupby(['target','ref'])
        assert by.size().eq(4).all() and by.n.nunique().eq(1).all()
        frames.append(by[['n','wis','logwis']].mean().reset_index().assign(model=arm))
    rows = []
    for target,d in pd.concat(frames).groupby('target'):
        for metric in ['wis','logwis']:
            if d[metric].notna().all():
                rows.extend(compare(d,[('offsets','calendar')],metric,target=target))
    pd.DataFrame(rows).to_csv(OUT/'flu-holiday-refit-paired.csv',index=False)


def freeze(study,ep,digest):
    folder = DATA/study
    name = MODELS[study]
    job, = [j for j in read_jobs(folder) if j['name']==name]
    x = []
    for seed in job['seeds']:
        model,corrector,problem,scenario = load_fit(folder,job,seed)
        assert ep['input_names']==problem.input_names(scenario.input_set) and ep['target_names']==problem.targets
        x.append(predict(model,corrector,scenario,ep,seed)['samples'][0])
    x = np.concatenate(x)
    assert x.shape==(4096,4,2,52) and np.isfinite(x).all()
    x[:,:,0] = np.floor(x[:,:,0]+.5)
    x[:,:,1] = x[:,:,1].clip(0,.25 if 'flu' in study else 1.)
    q = sampled_quantiles(x[None])[:,0]
    path = folder/'fall'/'unscored-20261216.npz'
    info = dict(issue=ISSUE,cutoff=ep['forecast_cutoff_utc'],dates=ep['target_dates'],locations=ep['locations'],
                targets=ep['target_names'],scenario=job['scenario'],seeds=job['seeds'],levels=LEVELS,q=q,
                dataset_sha256=digest,study=study,model=name)
    if not path.exists():
        temp = path.with_suffix('.tmp.npz')
        np.savez_compressed(temp,samples=x,**info)
        temp.replace(path)
    with np.load(path) as f:
        for k,v in dict(samples=x,**info).items():
            np.testing.assert_array_equal(f[k],v)
    idx = np.random.default_rng(1612).choice(4096,128,replace=False)
    np.savez_compressed(OUT/f'{study}-unscored.npz',samples=x[idx],member=idx,**info)
    return dict(study=study,model=name,draws=len(x),path=str(path),sha256=sha256(path),dataset_sha256=digest)


if __name__=='__main__':
    rows = []
    for disease in REFERENCE:
        ep,digest = snapshot(disease)
        print(disease,ep['target_dates'],ep['available'][-1].sum(1),digest,flush=True)
        if sys.argv[1]=='rank':
            for study in MODELS:
                if study.split('-')[1]==disease:
                    rows.append(freeze(study,ep,digest))
    if rows:
        pd.DataFrame(rows).to_csv(OUT/'unscored-20261216.csv',index=False)
        paired_fall()

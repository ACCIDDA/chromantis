"""Rebuild the four-model RSV benchmark with reporting errors from fitting seasons only."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.cv import season as season_of
from chromantis.experiment.provenance import sha256
from fall import OUT
from hub_weeks import summarize as calendar_scores
from issue_uncertainty import compare
from seasons import PROBLEM, read_model, summarize
from strict import DEST, replay_member, replay_path

SOURCE = Path('../nowcast-20261113/data/experiments/rv-s-r01')
CACHE = DEST/'rv-s-r01'
RECIPES = ['ref.Ball','ref.Bw','ref.A4c0','ref.A4i']


def jobs():
    with (SOURCE/'runs.csv').open() as stream:
        runs = {(r['name'],int(r['seed'])):SOURCE/r['attempt'] for r in csv.DictReader(stream)
                if r['status']=='complete'}
    result = [runs[name,seed] for name in RECIPES for seed in range(44,52)]
    assert len(set(result))==32
    return result


def verify(run,digest):
    for season in PROBLEM.folds:
        fold = run/f'eval_{season}'
        for filename in ['model.pt','nowcaster.pkl','half/forecasts.npz']:
            assert (fold/filename).is_file()
        meta = json.loads((fold/'manifest.json').read_text())
        assert meta['dataset_sha256']==digest and meta['held_out_season']==season
        assert meta['seed']==int(run.parent.name[1:])
        train = set(meta['fold']['training_seasons'])
        assert train=={f'{k}-{k+1}' for k in range(2022,2026)}-{season}
        errors = meta['reporting_errors']
        assert not errors['error_reference']
        assert {season_of(d) for d in errors['donor_origins']}=={max(train)}


def rank():
    runs = jobs()
    rows,issues,uncertainty = [],[],[]
    for view in ['reported','archived']:
        folder = CACHE/view
        folder.mkdir(parents=True,exist_ok=True)
        for season in PROBLEM.folds:
            with np.load(DEST/view/f'rsv-{season}.npz') as f:
                fixed = dict(f)
            paths = [(r if view=='reported' else replay_path(r))/f'eval_{season}'/'half/forecasts.npz' for r in runs]
            q = read_model(paths,fixed['dates'][:,0],fixed['locations'],fixed['targets'])
            # As for the other fixed mixtures, use the neighbor GRU's outcome panel.
            # A recipe can use extra inputs, but the forecast grid must be identical.
            fixed['rsv'] = q
            np.savez_compressed(folder/f'rsv-{season}.npz',**fixed)
            r,w = summarize('rsv',season,folder)
            rows.extend(dict(inputs=view,**x) for x in r)
            issues.extend(dict(inputs=view,**x) for x in w)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'rsv-training-errors.csv',index=False)
    weeks = pd.DataFrame(issues).rename(columns={'reference':'ref'})
    weeks['ref'] = weeks.ref.astype(str)
    weeks.to_csv(OUT/'rsv-training-errors-issues.csv',index=False)
    calendar_scores(weeks).to_csv(OUT/'hub-weeks-rsv-training-errors.csv',index=False)
    for (view,target,season),g in weeks.groupby(['inputs','target','season']):
        uncertainty.extend(compare(g,[('w0.5-0.5','w0-0'),('w1-1','w0-0'),('w0.5-1','w0.5-0.5')],
                                  target=target,inputs=view,season=season))
    pd.DataFrame(uncertainty).to_csv(OUT/'rsv-training-errors-uncertainty.csv',index=False)
    print(d.query("group=='states' and model in ['w0-0','w0.5-0.5','w1-1']").pivot(
        index=['target','season','inputs','n'],columns='model',values='wis').round(5))


if __name__=='__main__':
    action = sys.argv[1]
    if action=='member':
        replay_member(jobs()[int(sys.argv[2])])
    elif action=='rank':
        rank()
    else:
        runs = jobs()
        digest = sha256(Path('data/processed/panel-coverage-rsv.npz'))
        pending = []
        for i,r in enumerate(runs):
            if action=='plan':
                verify(r,digest)
            if any(not (replay_path(r)/f'eval_{s}'/'manifest.json').is_file() for s in PROBLEM.folds):
                pending.append(i)
        print(len(runs),'RSV reference members,',len(pending),'remaining')
        print(','.join(map(str,pending)))

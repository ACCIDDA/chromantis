"""Reconstruct only the label-free October–December 2026 snapshots used by the December 16 comparisons."""
from datetime import date, timedelta
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from fall import OUT, ROOT

CACHE = Path('data/experiments/rp16-fall-inputs')
REFERENCE = dict(flu='holidays',covid='national',rsv='neighbors')
DAYS = [(date(2026,10,14)+timedelta(weeks=i)).isoformat() for i in range(9)]
SEASON = '2026-2027'


def thursday(ep):
    """Replace only the health histories with Hub data posted by Thursday morning."""
    assert ep['issuance']=='2026-11-11' and not ep['target_available'].any()
    with np.load(CACHE/'nov12.npz') as bank:
        np.testing.assert_array_equal(bank['locations'],ep['locations'])
        np.testing.assert_array_equal(bank['dates'],ep['context_dates'])
        x = np.stack([bank[k] for k in ep['input_names']],axis=1)
    assert x.shape==ep['values'].shape and np.isfinite(x).any()
    return dict(ep,values=np.nan_to_num(x),available=np.isfinite(x),filled=np.zeros_like(x,dtype=bool),
                forecast_cutoff_utc='2026-11-12T16:00:00Z')


def snapshots(disease,view='archived'):
    if view=='thursday':
        return [thursday(e) if e['issuance']=='2026-11-11' else e for e in snapshots(disease)]
    with (CACHE/f'{disease}.pkl').open('rb') as f:
        data = pickle.load(f)
    eps = data[view]
    assert [e['issuance'] for e in eps]==DAYS
    assert not any(e['target_available'].any() for e in eps)
    if view=='archived':
        assert not any(e['filled'].any() for e in eps)
    return eps


def collect(disease):
    hub = 'flusight' if disease=='flu' else disease
    problem = Problem.load(f'problems/us-{disease}-production-coverage.json')
    assert problem.folds==(SEASON,)
    inputs = dict(archived=[],reported=[])
    rows = []
    for day in DAYS:
        # Both GRU references predicted six channels. Extract only this disease from their masks.
        record, = (ROOT/REFERENCE[disease]/day).glob('*/s42/operational-manifest.json')
        meta = json.loads(record.read_text())
        assert meta['issuance']==day and meta['forecast_hub']==hub and not meta['future_labels_used']
        assert tuple(meta['training_fold']['training_seasons'])==problem.training_folds
        panel_file = Path(meta['operational_dataset'])
        assert panel_file.parent==Path('data/operational-'+day.replace('-','')+'/processed').resolve()
        assert sha256(panel_file)==meta['operational_dataset_sha256']
        panel = for_hub(load(panel_file),hub)
        with np.load(record.parent/'forecasts.npz') as f:
            ix = [list(f['input_names']).index(name) for name in problem.targets]
            history = f['available'].shape[1]
            assert history==12 and not f['mask'].any()
            reported = np.take(f['available'][0],ix,axis=1)
            # The correction trees clear fill flags for both corrected weeks.
            # Recover pre-correction flags from the dated panel, never from forecast output.
            scenario = Scenario.from_string(meta['scenario'])
            assert scenario.correction_ed and scenario.correction_weeks==2
            for view,store in inputs.items():
                ep, = [e for e in episodes(panel,problem,problem.targets,history,view,require_labels=False)
                       if e['issuance']==day]
                assert ep['forecast_cutoff_utc']==f['forecast_cutoff_utc'][0]
                assert not ep['target_available'].any() and not ep['target_values'].any()
                np.testing.assert_array_equal(ep['locations'],f['locations'])
                np.testing.assert_array_equal(ep['target_dates'],f['target_dates'][0])
                store.append(ep)
            filled = inputs['reported'][-1]['filled']
            np.testing.assert_array_equal(inputs['reported'][-1]['available'],reported)
            np.testing.assert_array_equal(inputs['archived'][-1]['available'],reported & ~filled)
            flags = filled.copy()
            flags[-scenario.correction_weeks:] = False
            np.testing.assert_array_equal(flags,np.take(f['filled'][0],ix,axis=1))
        strict = inputs['archived'][-1]
        good = strict['available']
        np.testing.assert_array_equal(strict['values'][good],inputs['reported'][-1]['values'][good])
        for c,signal in enumerate(problem.targets):
            locs = np.asarray(strict['locations'])
            use = locs!='US'
            seen = good[:,c][:,use]
            flags = filled[:,c][:,use]
            rows.append(dict(disease=disease,issue=day,cutoff_utc=strict['forecast_cutoff_utc'],signal=signal,
                             fresh=seen[-1].sum(),stale=(~seen[-1]&seen.any(0)).sum(),absent=(~seen.any(0)).sum(),
                             fallback_cells=flags.sum(),latest_fallback=flags[-1].sum(),
                             fallback_states=' '.join(locs[use][flags.any(0)]),
                             us_fallback=filled[:,c,~use].sum(),dataset=panel_file.name,
                             dataset_sha256=meta['operational_dataset_sha256']))
    path = CACHE/f'{disease}.pkl'
    path.with_suffix('.tmp').write_bytes(pickle.dumps(inputs))
    path.with_suffix('.tmp').replace(path)
    return rows


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    df = pd.DataFrame([row for d in REFERENCE for row in collect(d)])
    assert len(df)==54 and (df.fresh+df.stale+df.absent).eq(51).all()
    df.to_csv(OUT/'fall-inputs.csv',index=False)
    print(df.groupby('signal')[['fresh','stale','absent','fallback_cells','us_fallback']].sum())
    print(df[df.fallback_cells>0][['issue','signal','fallback_states','fallback_cells']])

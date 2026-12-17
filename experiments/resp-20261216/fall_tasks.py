"""Freeze the filed task set and outcomes available on December 16, separately from inference inputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from fall import KEYS, LEVELS, OUT, live, scores
from fall_inputs import CACHE, REFERENCE, snapshots
from matched import GEO


def views(disease):
    return ['archived'] if disease=='flu' else ['archived','thursday']


def benchmark(disease,view):
    assert view in views(disease)
    return CACHE/f'{disease}-{view}-tasks.npz'


def prepare(disease):
    hub = 'flusight' if disease=='flu' else disease
    parent = 'b7' if disease=='flu' else disease
    network = REFERENCE[disease]
    forecasts,obs = live(hub)
    assert obs.target_end_date.max()=='2026-12-12'
    observed = obs.set_index(KEYS[1:]).observation
    assert observed.index.is_unique
    for view in views(disease):
        eps = snapshots(disease,view)
        dates = np.array([e['target_dates'] for e in eps],dtype='datetime64[D]')
        locs = eps[0]['locations']
        targets = eps[0]['target_names']
        assert targets==(f'nhsn_{disease}_admissions',f'nssp_{disease}_proportion')
        assert len(locs)==52 and locs[-1]=='US' and GEO.loc[list(locs)].is_unique
        np.testing.assert_array_equal(dates,dates[:,:1]+7*np.arange(4))
        shape = (len(eps),4,len(targets),len(locs))
        i,h,c,l = np.indices(shape).reshape(4,-1)
        names = np.array([f'wk inc {disease} hosp',f'wk inc {disease} prop ed visits'])
        index = pd.MultiIndex.from_arrays([dates[i,0].astype(str),dates[i,h].astype(str),
            GEO.loc[list(locs)].to_numpy()[l],names[c]],names=KEYS)
        assert index.is_unique
        filed = forecasts['submitted'].index
        assert filed.is_unique and filed.isin(index).all()
        take = index.isin(filed).reshape(shape)
        assert take[:3].all()==(disease!='covid') and take[3:].all()
        if disease=='covid':
            assert not take[:3].any()
        truth = observed.reindex(index.droplevel('reference_date')).to_numpy().reshape(shape)
        mask = take & np.isfinite(truth)
        assert not mask[dates>np.datetime64('2026-12-12')].any()
        visible = np.stack([e['available'] for e in eps])
        age = np.where(visible.any(1),visible[:,::-1].argmax(1),-1)
        data = dict(dates=dates,locations=locs,targets=targets,age=age,truth=truth,mask=mask,levels=LEVELS)
        for key in [parent,network,'submitted']+(['flusight'] if disease=='flu' else []):
            source = forecasts[key].copy()
            if disease!='flu' and key!='submitted':
                label = 'strict' if view=='archived' else 'thursday'
                path = Path(f'data/experiments/rp16-{label}-fall/{key}.csv')
                revised = pd.read_csv(path,dtype={'location':str}).set_index(KEYS)
                revised.columns = revised.columns.astype(float)
                assert revised.index.is_unique and len(revised)==416 and revised.index.isin(filed).all()
                assert (revised.index.get_level_values('reference_date')=='2026-11-14').all()
                source.loc[revised.index,LEVELS] = revised[LEVELS]
            q = source.reindex(index)[LEVELS].to_numpy(dtype=float).reshape(*shape,len(LEVELS))
            assert np.isfinite(q[mask]).all() and (np.diff(q[mask],axis=-1)>=0).all()
            data[key] = np.moveaxis(q,-1,0)
        half = (data[parent]+data[network])/2
        half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
        data['half'] = half

        # Require exact agreement with the separately scored fall comparisons.
        if disease=='flu':
            old = pd.read_csv(OUT/'fall-scores.csv').query("fall==2026 and hub=='flusight' and group=='states'")
            old = old[old.model.isin(['w0-0','w1-1','w0.5-0.5','flusight','submitted'])].copy()
            old['model'] = old.model.replace({'w0-0':parent,'w1-1':network,'w0.5-0.5':'half'})
        else:
            old = pd.read_csv(OUT/f'{label}-fall.csv')
            old = old[(old.period=='all')&(old.hub==hub)&(old.inputs==view)]
        assert len(old)==(10 if disease=='flu' else 8)
        for row in old.itertuples():
            j = list(names).index(row.target)
            use = mask[:,:,j].copy()
            use[:,:,-1] = False
            q = data[row.model][:,:,:,j][:,use].T
            stat = scores(q,truth[:,:,j][use],j==0)
            assert len(stat)==row.n
            np.testing.assert_allclose(stat[['wis','logwis','c50','c90','bias']].mean(),
                [row.wis,row.logwis,row.c50,row.c90,row.bias],rtol=1e-8,atol=1e-10,equal_nan=True)
        np.savez_compressed(benchmark(disease,view),**data)
        print(disease,view,'matched state tasks',mask[:,:,:,:-1].sum((0,1,3)),'US',mask[:,:,:,-1].sum((0,1)))


if __name__=='__main__':
    for disease in REFERENCE:
        prepare(disease)

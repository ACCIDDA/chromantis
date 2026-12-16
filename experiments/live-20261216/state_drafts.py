"""Assemble the flu peak and weekly files. Check each Dec 19 draft against its hub."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.production.hubs import HUBS
from flu_pair import pair
from score import ROOT, LEVELS

day, ref = '2026-12-16', '2026-12-19'
file = ref+'-ACCIDDA-Chromantis.csv'
models = dict(flusight=['b7','flusight','holidays','shifted','equal'],
              covid=['covid','national'], rsv=['rsv','neighbors'])
types = dict(location=str, output_type_id=str, horizon='Int64')


def allowed(field):
    return set((field.get('optional') or [])+(field.get('required') or []))


def check(d, hub, folder):
    spec = HUBS[hub]
    tasks = [t for r in json.loads((folder/'hub-config/tasks.json').read_text())['rounds']
             for t in r['model_tasks'] if ref in allowed(t['task_ids']['reference_date'])]
    weekly = set(spec['targets'])
    peaks = {'peak inc flu hosp','peak week inc flu hosp'} if hub=='flusight' else set()
    assert set(d.target)==weekly|peaks and d.reference_date.eq(ref).all()
    assert np.isfinite(d.value).all() and d.value.ge(0).all()
    assert not d.duplicated(['target','location','horizon','output_type','output_type_id']).any()
    for name,g in d.groupby('target'):
        t, = [t for t in tasks if name in allowed(t['task_ids']['target'])]
        ids = t['task_ids']
        assert len(set(g.location))==52 and set(g.location)==allowed(ids['location'])-{'72'}
        if name in weekly:
            assert set(g.horizon)=={0,1,2,3}<=allowed(ids['horizon'])
            assert (pd.to_datetime(g.target_end_date)==pd.Timestamp(ref)+pd.to_timedelta(7*g.horizon.astype(int),unit='D')).all()
            if name.endswith('hosp'):
                assert g.value.mod(1).eq(0).all()
            else:
                assert g.value.le(spec['maximums'].get(name,1)).all()
            assert set(g.output_type)==({'quantile'} if hub=='flusight' else {'quantile','sample'})
        else:
            assert g[['horizon','target_end_date']].isna().all().all()
            assert set(g.output_type)==({'pmf'} if 'week' in name else {'quantile'})
        for kind,z in g.groupby('output_type'):
            rule=t['output_type'][kind]
            if kind=='sample':
                params=rule['output_type_id_params']
                assert z.output_type_id.str.len().le(params['max_length']).all()
                counts=z.groupby(['location','output_type_id']).size()
                assert counts.eq(4).all() and len(counts)==52*200
                assert counts.groupby(level=0).size().eq(200).all()
                assert params['min_samples_per_task']<=200<=params['max_samples_per_task']
                continue
            q=z.pivot(index=['location','horizon'] if name in weekly else 'location',columns='output_type_id',values='value')
            assert len(q)==(208 if name in weekly else 52) and q.notna().all().all()
            required=rule['output_type_id']['required']
            if kind=='quantile':
                q.columns=q.columns.astype(float)
                assert set(q.columns)==set(required)==set(LEVELS)
                assert (np.diff(q[LEVELS],axis=1)>=0).all()
            else:
                assert set(q.columns)==set(required) and np.allclose(q.sum(axis=1),1)


def assemble(hub):
    folder=Path(HUBS[hub]['clone'])
    rows=[]
    if hub=='flusight':
        peaks=pd.read_csv(ROOT/'peak'/f'{ref}-peaks.csv',dtype=types)
        (ROOT/'equal'/day).mkdir(exist_ok=True,parents=True)
        pair(ref,day).to_csv(ROOT/'equal'/day/file,index=False)
    for key in models[hub]:
        path=ROOT/key/day/file
        d=pd.read_csv(path,dtype=types)
        if hub=='flusight':
            d=pd.concat([d,peaks],ignore_index=True)
            path=ROOT/'combined'/key/file
            path.parent.mkdir(parents=True,exist_ok=True)
        else:
            p=pd.read_parquet(path.with_suffix('.parquet'))
            for col in ['reference_date','target_end_date']:
                p[col]=p[col].astype(str)
            pd.testing.assert_frame_equal(p,d,check_dtype=False,rtol=1e-12,atol=1e-12)
        check(d,hub,folder)
        if hub=='flusight':
            d.to_csv(path,index=False)
        q=d[d.output_type=='quantile'].pivot(index=['target','location','horizon'],columns='output_type_id',values='value')
        q.columns=q.columns.astype(float)
        rows.append(q[[.05,.5,.95]].reset_index().assign(model=key))
        print(key,len(d),path)
    table=pd.concat(rows,ignore_index=True).rename(columns={.05:'p05',.5:'median',.95:'p95'})
    (ROOT/'comparison').mkdir(exist_ok=True)
    table.to_csv(ROOT/'comparison'/f'{hub}-intervals.csv',index=False)
    print(table[(table.location=='US')&table.horizon.notna()].pivot(index=['target','model'],columns='horizon',values='median').round(6))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hubs',nargs='+',choices=list(models))
    for hub in parser.parse_args().hubs:
        assemble(hub)

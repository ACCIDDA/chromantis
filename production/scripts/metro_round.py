"""Splice the four-week ED draws into the season draws and append California admissions."""
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def assemble(root, ref):
    end = '2027-06-12'
    boundary = str(date.fromisoformat(ref) + timedelta(weeks=3))
    keys = ['reference_date','target_end_date','location','target']
    ids = [f'S{i}' for i in range(1,101)]

    def read(name):
        d = pd.read_parquet(next((root/name).glob(f'{ref}*.parquet')))
        for k in keys[:2]:
            d[k] = d[k].astype(str)
        return d[d.target_end_date <= end].pivot(index=keys, columns='output_type_id', values='value')[ids]

    short, long = read('winner'), read('fullseason')
    assert len(short) == 4*103 and short.index.get_level_values('target_end_date').max() == boundary
    # Every short member continues with the long path of the same week-three rank.
    tail = long[long.index.get_level_values('target_end_date') > boundary].copy()
    for loc in short.index.get_level_values('location').unique():
        key = (ref, boundary, loc, 'Flu ED visits pct')
        rank = np.argsort(long.loc[key].to_numpy())[np.argsort(np.argsort(short.loc[key].to_numpy()))]
        ix = tail.index.get_level_values('location') == loc
        tail.loc[ix, :] = tail.loc[ix].to_numpy()[:,rank]
    ed = pd.concat([short,tail]).stack().rename('value').reset_index()
    ed['output_type'] = 'sample'
    ca = pd.read_parquet(root/'california'/f'{ref}-california.parquet')
    assert not set(ca.output_type_id) & set(ed.output_type_id)
    data = pd.concat([ed, ca[ed.columns]], ignore_index=True)
    for k in keys[:2]:
        data[k] = data[k].astype(str)
    assert data.reference_date.eq(ref).all() and data.output_type.eq('sample').all()
    assert np.isfinite(data.value).all() and data.value.ge(0).all() and ed.value.le(100).all()
    assert not data.duplicated(keys+['output_type_id']).any()
    assert data.groupby(keys).size().eq(100).all()
    assert data.groupby(['location','target']).output_type_id.nunique().eq(100).all()
    tasks = json.loads((root/'source/tasks.json').read_text())['rounds']
    for target, sub in data.groupby('target'):
        t, = [t['task_ids'] for r in tasks for t in r['model_tasks']
              if ref in t['task_ids']['reference_date']['optional'] and target in t['task_ids']['target']['optional']]
        first = date.fromisoformat(ref) - timedelta(weeks=int(target=='Flu hosp admits'))
        weeks = pd.date_range(first,end,freq='W-SAT').strftime('%Y-%m-%d')
        assert set(sub.target_end_date) == set(weeks) <= set(t['target_end_date']['optional'])
        assert set(sub.location) == set(t['location']['optional'])
        assert len(sub) == len(weeks)*100*sub.location.nunique()
        print(target, sub.location.nunique(), len(weeks), len(sub), sub.value.max())
    for k in keys[:2]:
        data[k] = pd.to_datetime(data[k]).dt.date
    schema = pq.read_schema('production/submissions/2026-12-19/metrocast/2026-12-19-ACCIDDA-Chromantis.parquet').remove_metadata()
    path = root.parent/'review/metrocast'/f'{ref}-ACCIDDA-Chromantis.parquet'
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(data,schema=schema,preserve_index=False),path)
    pd.testing.assert_frame_equal(pd.read_parquet(path),data[schema.names],check_dtype=False)
    print(path)


if __name__ == '__main__':
    assemble(Path(sys.argv[1]), sys.argv[2])

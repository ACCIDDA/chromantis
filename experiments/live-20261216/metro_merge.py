"""Validate the California and ED drafts for Dec 19 with the public hub task definition."""
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from metro import ROOT, draft

ref = '2026-12-19'
ca = pd.read_parquet(ROOT/'california'/f'{ref}-california.parquet')
tasks = json.loads((ROOT/'source/tasks.json').read_text())['rounds'][-1]['model_tasks']
schema = pq.read_schema('production/submissions/2026-12-12/metrocast/2026-12-12-ACCIDDA-Chromantis.parquet').remove_metadata()
for n in (50,75,100):
    draft(n)
    ed = pd.read_parquet(ROOT/f'ed-{n}.parquet')
    assert not set(ca.output_type_id) & set(ed.output_type_id)
    d = pd.concat([ed, ca[ed.columns]],ignore_index=True)
    for key in ('reference_date','target_end_date'):
        d[key] = pd.to_datetime(d[key]).dt.date
    assert set(d.reference_date.astype(str))=={ref}
    assert d.output_type.eq('sample').all() and d.value.ge(0).all()
    assert ed.value.le(100).all()
    assert d.groupby(['location','target_end_date']).output_type_id.nunique().eq(100).all()
    assert not d.duplicated(['target','location','target_end_date','output_type_id']).any()
    for task in tasks:
        t = task['task_ids']
        sub = d[d.target.isin(t['target']['optional'])]
        assert ref in t['reference_date']['optional']
        assert set(sub.location)<=set(t['location']['optional'])
        assert set(sub.target_end_date.astype(str))<=set(t['target_end_date']['optional'])
        print(n, t['target']['optional'], sub.location.nunique(), sub.target_end_date.min(),sub.target_end_date.max())
    assert len(ed)==103*26*100 and len(ca)==7*27*100
    folder = ROOT/f'draft-{n}'
    folder.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pandas(d,schema=schema,preserve_index=False),folder/f'{ref}-ACCIDDA-Chromantis.parquet')

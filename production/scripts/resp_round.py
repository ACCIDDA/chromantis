"""Assemble one respiratory Hub draft, keeping the previous method for the same issuance."""
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from chromantis.evaluation.quantiles import LEVELS
from chromantis.experiment.provenance import sha256
from chromantis.production import ed_trees
from chromantis.production.hubs import HUBS
from chromantis.production.weekly import FLU_RELEASES, blend_ed, flu_weekly, match_ranks

types = dict(location=str, output_type_id=str, horizon='Int64')


def allowed(field):
    return set((field.get('optional') or [])+(field.get('required') or []))


def check(d, hub, folder, ref):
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


def weekly_peaks(root, ref, weekly, clone):
    """Keep the seasonal peak unless a weekly draw exceeds it, pairing draws by rank within each week."""
    from chromantis.production.season_peak import hub_rows, plot, HISTORY_WEEKS
    with np.load(root/'peak/paths.npz') as f:
        weeks, locations, paths = f['weeks'].tolist(), f['locations'].tolist(), f['paths'].astype(float)
    codes = pd.read_csv(clone/'auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location.loc[locations]
    now = weeks.index(ref)-1
    assert weeks[now] == json.loads((root/'peak/manifest.json').read_text())['last_reported_week']
    hosp = weekly[weekly.target=='wk inc flu hosp']
    # Replacing all four weeks would create an artificial rebound when switching
    # back to the season model in January. Change only violated path maxima.
    maximum = paths[:,HISTORY_WEEKS:].max(axis=1)
    for date_, group in hosp.groupby('target_end_date'):
        if date_ not in weeks[HISTORY_WEEKS:]:
            continue
        i = weeks.index(date_)
        assert i == now+1+group.horizon.iloc[0]
        q = group.pivot(index='output_type_id',columns='location',values='value')
        q.index = q.index.astype(float)
        draw = match_ranks(paths[:,i].argsort(axis=0,kind='stable'),q.loc[LEVELS,codes].to_numpy())
        paths[:,i] = np.where(draw > maximum,draw,paths[:,i])
        maximum = np.maximum(maximum,draw)
    rows = hub_rows(ref,weeks,locations,paths)
    peak = rows[rows.output_type=='quantile'].pivot(index='output_type_id',columns='location',values='value')
    high = hosp[hosp.target_end_date.isin(weeks[HISTORY_WEEKS:])].pivot_table(
        index='output_type_id',columns='location',values='value',aggfunc='max')
    high.index = high.index.astype(float)
    assert (peak.loc[LEVELS,codes].to_numpy() >= high.loc[LEVELS,codes].to_numpy()).all()
    folder = root/'review/flusight'
    folder.mkdir(parents=True, exist_ok=True)
    plot(folder/f'{ref}-ACCIDDA-Chromantis-flu-season-peak-size-and-week.pdf',ref,weeks,now,locations,paths,{})
    return rows.replace({'horizon':{'':pd.NA},'target_end_date':{'':pd.NA}})


def assemble(day, hub):
    ref = str(date.fromisoformat(day) + timedelta(days=3))
    file = ref+'-ACCIDDA-Chromantis.csv'
    stamp = day.replace('-','')
    root = Path(f'production/output/live-{stamp}')
    panel = Path(f'data/operational-{stamp}/processed/panel-coverage.npz')
    clone = Path(HUBS[hub]['clone'])
    releases = {'flusight':FLU_RELEASES,'covid':['covid-blend-20261202'],'rsv':['rsv-four-cs050']}[hub]
    paths = [root/name/file for name in releases]
    records = [json.loads(p.with_suffix('.json').read_text()) for p in paths]
    for p, r in zip(paths,records):
        assert r['issuance']==day and sha256(panel)==r['operational_panel_sha256']
        assert sha256(p)==r['output_sha256'] and r['hub_tasks_sha256']==sha256(clone/'hub-config/tasks.json')
    if hub=='flusight':
        members = {key:sorted((paths[-1].parent/'forecasts'/key).glob('s*')) for key in records[-1]['release']['recipes']}
        final, baseline = flu_weekly(paths[0], paths[1], members, clone)
        assert json.loads((root/'peak/manifest.json').read_text())['issuance']==day
        peaks = weekly_peaks(root,ref,final,clone)
        final = pd.concat([final,peaks],ignore_index=True)
        final['horizon'] = final.horizon.astype('Int64')
        note = ('Holiday MLP trained on 2022-23 through 2025-26 with simulated preliminary reports and extra ED delay. '
                'Reconstruct four revised weeks and forecast four more. Shift paths halfway to the B7/holiday week 0 '
                'quantiles and average adjusted quantiles over both learning rates. Pair weekly admission draws with '
                'seasonal paths by rank within each week. If a draw exceeds the seasonal peak, update its size and date.')
    else:
        source = paths[0].with_suffix('.parquet')
        assert sha256(source)==records[0]['parquet_sha256']
        baseline = pd.read_parquet(source)
        locations, q = ed_trees.forecast(hub, panel, day)
        np.savez_compressed(root/f'{hub}-trees.npz',locations=locations,quantiles=q,levels=LEVELS)
        final = blend_ed(baseline,hub,q,locations,clone)
        note = (f'Keep {releases[0]} admissions. Average ED quantiles equally with seven-leaf boosted trees '
                'trained on simulated preliminary histories and revised future levels for 2022-23 through 2025-26. '
                'RSV admission labels start November 2024. Match ED sample ranks to the new quantiles.')
    folder = root/'review'/hub
    folder.mkdir(parents=True,exist_ok=True)
    csv = folder/file
    baseline.to_csv(root/f'{hub}-previous.csv',index=False)
    final.to_csv(csv,index=False)
    saved = pd.read_csv(csv,dtype=types,float_precision='round_trip')
    check(saved,hub,clone,ref)
    info = dict(definition=dict(note=note),issuance=day,rows=len(final),output_sha256=sha256(csv),
                operational_panel_sha256=sha256(panel),hub_tasks_sha256=records[0]['hub_tasks_sha256'],
                components={str(p):sha256(p.with_suffix('.json')) for p in paths})
    if hub=='flusight':
        info['season_paths_sha256'] = sha256(root/'peak/paths.npz')
    else:
        parquet = csv.with_suffix('.parquet')
        pq.write_table(pa.Table.from_pandas(final, schema=pq.read_schema(source).remove_metadata(), preserve_index=False),parquet)
        typed = pd.read_parquet(parquet)
        pd.testing.assert_frame_equal(typed,final,check_exact=True)
        info['parquet_sha256'] = sha256(parquet)
        info['tree_quantiles_sha256'] = sha256(root/f'{hub}-trees.npz')
    csv.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(csv, len(final))
    print(saved[(saved.location=='US') & (saved.output_type_id=='0.5')].pivot(index='target',columns='horizon',values='value'))


if __name__=='__main__':
    assemble(*sys.argv[1:])

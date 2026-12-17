"""Compare the November 11 fallback values with the data present when the Hubs accepted the filings."""
from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from fall_inputs import CACHE, DAYS, OUT, snapshots
from matched import GEO

# Hub target update, then accepted Chromantis forecast for reference Saturday Nov 14.
COMMITS = {
    'covid': ('covid19', '9770210a14b7a8e534ee4c6fe7ee59525752d091', 'c45fe6996a3d742b5297b364e01fe7b57421a027'),
    'rsv': ('rsv', '5790cb75554338b2b859f159b9f8d468e7d93b06', '4655f1b0e3ebf79a497140cdf78772df52768487'),
}
NAME = '2026-11-14-ACCIDDA-Chromantis.parquet'
TARGET = 'target-data/time-series.parquet'


def audit(hub,bank):
    slug,update,accepted = COMMITS[hub]
    repo = Path(f'production/hubs/{slug}-forecast-hub')
    if not (repo/'.git').exists():
        repo = repo.with_name(repo.name+'-fork')

    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])

    def timestamp(commit):
        stamp = git('show','-s','--format=%cI',commit).decode().strip()
        return pd.Timestamp(stamp).tz_convert('America/New_York')

    git('merge-base','--is-ancestor',update,accepted)
    published,merged = map(timestamp,[update,accepted])
    assert published < merged and published.date()==merged.date()==pd.Timestamp('2026-11-12').date()
    assert git('rev-parse',update+':'+TARGET)==git('rev-parse',accepted+':'+TARGET)
    sent = Path('production/submissions/2026-11-14')/hub/NAME
    assert git('show',accepted+':model-output/ACCIDDA-Chromantis/'+NAME)==sent.read_bytes()
    table = pd.read_parquet(BytesIO(git('show',update+':'+TARGET)))
    assert not table.duplicated(['target','location','target_end_date','as_of']).any()
    assert pd.to_datetime(table.as_of).max().date()<=published.date()
    table.target_end_date = table.target_end_date.astype(str)
    assert table.target_end_date.max()=='2026-11-07'
    i = DAYS.index('2026-11-11')
    strict = snapshots(hub)[i]
    replay = snapshots(hub,'reported')[i]
    assert pd.Timestamp(strict['forecast_cutoff_utc']) < published
    assert not replay['target_available'].any()
    for c,target in enumerate([f'wk inc {hub} hosp',f'wk inc {hub} prop ed visits']):
        d = table[table.target==target].sort_values('as_of').drop_duplicates(['target_end_date','location'],keep='last')
        latest = d.pivot(index='target_end_date',columns='location',values='observation')
        latest = latest.reindex(index=replay['context_dates'],columns=GEO.loc[list(replay['locations'])]).to_numpy()
        earlier = np.where(replay['available'][:,c],replay['values'][:,c],np.nan)
        filled = replay['filled'][:,c]
        np.testing.assert_array_equal(filled,replay['available'][:,c]&~strict['available'][:,c])
        same = np.isclose(latest,earlier,rtol=1e-6,atol=1e-10,equal_nan=True)
        assert same[filled].all() and same[-1].all()
        np.testing.assert_array_equal(replay['locations'],bank['locations'])
        np.testing.assert_array_equal(replay['context_dates'],bank['dates'])
        bank[replay['input_names'][c]] = latest.astype('float32')
        # Some Wednesday values also received revisions on Thursday. These were
        # kept at Wednesday values in both replays, so don't call this a full Thursday run.
        yield dict(hub=hub,signal=target,cutoff_utc=strict['forecast_cutoff_utc'],published=published,merged=merged,
                   target_commit=update,forecast_commit=accepted,filled=filled.sum(),matches=same[filled].sum(),
                   latest_filled=filled[-1].sum(),older_differences=(~same[:-1]).sum(),
                   latest_differences=(~same[-1]).sum())


if __name__=='__main__':
    # The RSV networks can also see flu and COVID. Verify all six inputs by 11 am Eastern.
    e = snapshots('flu')[DAYS.index('2026-11-11')]
    bank = dict(locations=e['locations'],dates=e['context_dates'])
    repo = 'production/hubs/FluSight-forecast-hub'
    commit = '0f787cfd8da6cb54eb7bfd7cb7586d5063af97e7'
    time = subprocess.check_output(['git','-C',repo,'show','-s','--format=%cI',commit])
    assert pd.Timestamp(time.decode().strip()) < pd.Timestamp('2026-11-12T11:00:00-05:00')
    for c,name in enumerate(['target-hospital-admissions','target-ed-visits-prop']):
        raw = subprocess.check_output(['git','-C',repo,'show',f'{commit}:target-data/{name}.csv'])
        d = pd.read_csv(BytesIO(raw),dtype={'location':str})
        latest = d.pivot(index='date',columns='location',values='value').reindex(
            index=bank['dates'],columns=GEO.loc[list(bank['locations'])]).to_numpy()
        np.testing.assert_allclose(latest,np.where(e['available'][:,c],e['values'][:,c],np.nan),rtol=1e-6)
        bank[e['input_names'][c]] = latest.astype('float32')
    df = pd.DataFrame([row for hub in COMMITS for row in audit(hub,bank)])
    assert (df.published < pd.Timestamp('2026-11-12T11:00:00-05:00')).all()
    np.savez_compressed(CACHE/'nov12.npz',**bank)
    df.to_csv(OUT/'holiday-audit.csv',index=False)
    print(df.drop(columns=['target_commit','forecast_commit']).to_string(index=False))

"""Write archived four-week paths for analysis, with one row per draw, week and location."""
from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path('data/experiments/rp16-direct')
OUT = ROOT/'archived-trajectories.parquet'
MODELS = {'native':'network','tree':'tree','shared':'common_blend','previous':'disease_blend'}
NOTES = {
    'scope':'Retrospective research only. 128 sampled members out of 4096, learning rate 0.0005. Full scores use all members.',
    'dates':'Each Saturday reference date starts a four-week path. Replay uses reports available by the archived Hub deadline. No revised fills.',
    'key':'Keep disease, reference_date and draw_id together across all targets, weeks and locations. Draw IDs are independent across diseases and issues. US is modeled separately.',
    'units':'Admissions are counts. ED shares are fractions of all emergency visits. Input age is weeks behind the expected last report. Minus one indicates no visible report in 12 weeks.',
    'training':'Train on 2022-23 through 2025-26 excluding the evaluation season. Refit on all four seasons for fall 2026. RSV admissions begin November 2, 2024. Neural forecasts use simulated preliminary inputs to learn four revised recent and four revised future weeks of both targets.',
    'network':'Intact growth draws from the flu holiday MLP with extra ED delays, RSV four-neighbor GRU with national reporting gaps, or COVID national GRU with historical continuations and smaller admission histories.',
    'tree':'Use the same member ranks with pooled seven-leaf tree quantiles. Trees learn revised future changes from simulated preliminary reports. RSV and COVID include gaps and COVID admission trees also use scaled counts and labels.',
    'common_blend':'When admissions are current, mix values within the same draw with 25% tree weight on admissions and 50% on ED. When delayed or missing, use tree paths.',
    'disease_blend':'Same member ranks with disease-specific weekly quantiles. See flu_blends, rsv_finalists and respiratory_blends in experiments/resp-20261216/refit.py.',
    'flu':'For admissions use equal B7 and holiday quantiles when both feeds are current, otherwise equal gap-trained network and trees. ED uses half trees, one quarter B7 and one quarter ED-delay network.',
    'rsv':'For current admissions use 37.5% four-model parent, 37.5% regional and national GRU and 25% trees. ED uses half GRU and half trees. One week late uses equal GRU and trees for both targets. For longer or absent admission reports use only trees.',
    'covid':'For current admissions use 75% six-model parent and 25% scaled trees. Otherwise use scaled outage trees. For current ED transition from equal parent and national GRU to trees by week two. For late ED average the neural blend and outage trees.'
}


def table(disease,season):
    with np.load(ROOT/f'{disease}-{season}-archived-base'/'examples.npz') as f:
        # Restrict to scored issues. Retain every forecast week even if the later outcomes were unavailable.
        ix = np.flatnonzero(f['mask'].any((1,2,3)))
        dates,age,locations = f['dates'][ix],f['age'][ix],f['locations']
        member,seeds = f['member'],f['seeds']
        assert len(set(member))==128 and len(seeds)==8 and locations[-1]=='US'
        np.testing.assert_array_equal(dates,dates[:,:1]+7*np.arange(4))
        i,l,m,h = np.indices((len(ix),52,128,4),dtype=np.int16).reshape(4,-1)
        data = dict(disease=np.repeat(disease,len(i)),season=np.repeat(season,len(i)),
                    reference_date=dates[i,0],target_end_date=dates[i,h],location=locations[l],
                    draw_id=member[m].astype('int16'),network_seed=seeds[member[m]//512].astype('int16'),
                    horizon=h.astype('int8'),admission_age=age[i,0,l].astype('int8'),ed_age=age[i,1,l].astype('int8'))
        for k,label in MODELS.items():
            x = f[k][ix]
            assert x.shape==(len(ix),128,4,2,52) and np.isfinite(x).all() and x.min()>=0
            counts,share = x[i,m,h,0,l],x[i,m,h,1,l]
            assert (counts==counts.astype('int32')).all() and share.max()<=1.
            data[label+'_admissions'] = counts.astype('int32')
            data[label+'_ed_share'] = share
        return pa.table(data).replace_schema_metadata({'forecast_notes':json.dumps(NOTES)})


def export():
    tmp = OUT.with_suffix('.tmp.parquet')
    schema = None
    total = 0
    for d in ['flu','rsv','covid']:
        for season in ['2024-2025','2025-2026','2026-2027']:
            t = table(d,season)
            if schema is None:
                schema = t.schema
                writer = pq.ParquetWriter(tmp,schema,compression='zstd',use_dictionary=t.column_names[:10])
            writer.write_table(t,row_group_size=8*52*128*4)
            total += len(t)
            print(d,season,len(t),flush=True)
    writer.close()
    assert pq.ParquetFile(tmp).metadata.num_rows==total==333*128*4*52
    tmp.replace(OUT)


if __name__=='__main__':
    export()

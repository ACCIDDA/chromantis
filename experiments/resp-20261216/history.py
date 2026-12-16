"""Align historical state surveillance rates by reference week, preserving missing observations."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('data/processed')
RATES = Path('data/raw/delphi_flusurv/snapshots/20261007T203055.181150Z/signal=rate_overall/geo_type=state/archive.csv.gz')


def main():
    with np.load(ROOT/'flu-history-2016.npz') as panel:
        data = {k:panel[k] for k in panel.files}
    dates = data['dates'].astype(str)
    assert max(dates)<'2022-08-01' and (np.diff(dates.astype('datetime64[D]')).astype(int)==7).all()
    df = pd.read_csv(RATES)
    df = df[(df.report_time<'2022-08-01') & (df.reference_time<'2022-08-01') & (df.fill_method=='source')]
    assert (df.report_time.str[:10]>=df.reference_time).all()
    latest = df.sort_values('report_time').drop_duplicates(['reference_time','geo_value'],keep='last')
    table = latest.pivot(index='reference_time',columns='geo_value',values='value')
    rates = table.reindex(index=dates,columns=data['locations']).to_numpy(dtype='float32')
    assert np.nanmin(rates)>=0
    common = np.isfinite(rates) & np.isfinite(data['matched']) & np.isfinite(data['positivity'])
    print('Historical common state-weeks',common.sum(),data['locations'][common.any(0)],dates[common.any(1)][[0,-1]])
    assert common.sum()>0
    np.savez_compressed(ROOT/'flu-sources-20261216.npz',**data,flusurv=rates)


if __name__=='__main__':
    main()

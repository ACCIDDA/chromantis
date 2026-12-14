"""Match ILINet and clinical lab reports available before August 2022."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path('data/processed')
    with np.load(root / 'historical_ili.npz') as p:
        ili, dates, locations = p['values'], p['dates'], p['locations']
    if max(dates) >= '2022-08-01':
        raise ValueError('Modern ILI in historical archive')
    labs = Path('data/raw/delphi_fluview_clinical/snapshots/20261209T212843.079193Z')

    def positivity(suffix):
        d = pd.read_csv(labs / f'signal=pct_positive{suffix}/geo_type=state/archive.csv.gz')
        d = d[(d.report_time < '2022-08-01') & (d.reference_time < '2022-08-01')]
        d = d.sort_values('report_time').drop_duplicates(['reference_time', 'geo_value'], keep='last')
        table = d.pivot(index='reference_time', columns='geo_value', values='value')
        values = table.reindex(index=dates, columns=locations).to_numpy(dtype=np.float32) / 100
        if not 0 <= np.nanmin(values) <= np.nanmax(values) <= 1:
            raise ValueError('Invalid fraction positive')
        return values

    total, a, b = map(positivity, ('', '_a', '_b'))
    if np.nanmax(np.abs(total - a - b)) > .00011:
        raise ValueError('A and B do not sum to overall positivity within rounding')
    # Match every arm on observed state-weeks and require a usable scale for each wave.
    common = np.isfinite(ili + total + a + b)
    keep = common.sum(0) >= 104
    for wave in (ili, total, ili * total, ili * a, ili * b):
        keep[keep] = np.nanquantile(np.where(common, wave, np.nan)[:, keep], .95, axis=0) > 0
    common &= keep
    if not common.any():
        raise ValueError('No common weeks')
    matched = np.where(common, ili, np.nan)
    path = root / 'flu-history-2016.npz'
    np.savez_compressed(path, dates=dates, locations=locations, values=ili, matched=matched,
                        positivity=np.where(common, total, np.nan), plus=matched * total,
                        plus_a=matched * a, plus_b=matched * b)
    print(path, dates[common.any(1)][[0, -1]], common.sum(), locations[keep])


if __name__ == '__main__':
    main()

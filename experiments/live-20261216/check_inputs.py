"""Check each fitted model's December 16 input week against the public target files."""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.production.hubs import HUBS, truth

root = Path('data/operational-20261216/processed')
for hub, panel, disease in [('flusight','panel','flu'), ('flusight','panel-coverage','flu'),
                            ('covid','panel-coverage','covid'), ('rsv','panel-rsv','rsv')]:
    p = for_hub(load(root/(panel+'.npz')),hub)
    assert str(p['issuance_dates'][-1])=='2026-12-16' and str(p['dates'][-1])=='2026-12-12'
    folder = Path(HUBS[hub]['clone'])
    geo = pd.read_csv(folder/'auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location
    fips = geo.loc[p['locations']]
    assert len(fips)==fips.nunique()==52
    for target in HUBS[hub]['targets']:
        signal = f'nhsn_{disease}_admissions' if target.endswith('hosp') else f'nssp_{disease}_proportion'
        v = p['asof_targets'][-1,-1,:,list(p['target_names']).index(signal)]
        reports = truth(lambda f:(folder/f).read_bytes(),target)
        expected = reports[reports.date==pd.Timestamp('2026-12-12')].set_index('location').value.reindex(fips)
        print(hub, panel, signal, 'US',v[fips.to_numpy()=='US'], 'missing',p['locations'][~np.isfinite(v)],flush=True)
        np.testing.assert_allclose(v,expected.to_numpy(),rtol=1e-6,atol=1e-10,equal_nan=True)
    del p

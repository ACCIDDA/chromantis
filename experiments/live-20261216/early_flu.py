"""One issue only. FluSight published both weekly CSVs before the other hubs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from chromantis.dataset.build import build, save
from chromantis.experiment.provenance import sha256

root = Path('data/live16-flu-early')
hub = Path('production/hubs/FluSight-forecast-hub')
fips = pd.read_csv(hub/'auxiliary-data/locations.csv', dtype=str).set_index('abbreviation').location
day = '2026-12-16'
for suffix in ('', '-coverage'):
    spec = f'datasets/respiratory-us-weekly{suffix}.json'
    p = build(root, spec=spec, start='2026-07-04', truth_day=day, workers=1, sources=['kinsa_ili'])
    assert str(p['issuance_dates'][-1]) == day and str(p['dates'][-1]) == '2026-12-12'
    meta = json.loads(p['metadata'])
    meta['snapshots'] = {'pophive_kinsa_ili':meta['snapshots']['pophive_kinsa_ili']}
    assert meta['snapshots']['pophive_kinsa_ili'].startswith('20261216')
    # The current CSVs are one snapshot, not vintages for earlier Wednesdays.
    for key in ['issuance_dates', 'asof_targets','asof_covariates','asof_covariates_national']:
        p[key] = p[key][-1:].copy()
    p['issuance_cutoffs_utc'] = p['issuance_cutoffs_utc'][:,-1:]
    for k in list(p):
        if k.startswith('hub_') and k!='hub_names':
            p[k] = p[k][:0]
    for signal, source in [('nhsn_flu_admissions','target-hospital-admissions.csv'),('nssp_flu_proportion','target-ed-visits-prop.csv')]:
        path = hub/'target-data'/source
        data = pd.read_csv(path, dtype={'location':str})
        assert data.date.max()=='2026-12-12'
        v = data.pivot(index='date',columns='location',values='value').reindex(index=p['dates'].astype(str),columns=fips.loc[p['locations']]).to_numpy()
        assert np.isfinite(v[-1]).sum()>=50 and np.nanmin(v)>=0
        if signal.startswith('nssp'):
            assert np.nanmax(v)<1 and np.isclose(v[-1,-1],.0335)
        else:
            assert v[-1,-1]==19727
        k = list(p['target_names']).index(signal)
        p['targets'][:,:,k] = p['asof_targets'][0,:,:,k] = v
        meta['snapshots'][source] = sha256(path)
        meta['available_sources'].append(signal)
        meta['omitted_sources'].remove(signal)
        print(signal,v[-1,-1],p['locations'][~np.isfinite(v[-1])])
    meta['asof'] = 'Dec 16 FluSight CSVs, current issue only. Kinsa from the Dec 16 PopHIVE archive.'
    meta['finalized_admissions_policy'] = 'Current FluSight admissions without overrides'
    p['metadata'] = json.dumps(meta)
    print('Kinsa',p['asof_covariates_national'][0,-4:,0])
    save(p,root/'processed'/f'panel{suffix}.npz')

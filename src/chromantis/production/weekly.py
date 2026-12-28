"""Combine the frozen weekly respiratory releases for the 2026-27 season."""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.evaluation.quantiles import LEVELS

FLU_RELEASES = ('b7-cs050', 'live16-holidays', 'flu-paths-1226')
KEYS = ['target','horizon','location','output_type_id']


def match_ranks(order, quantiles):
    """Keep each draw's rank, pinning both order statistics at each published quantile."""
    knots = LEVELS * (len(order)-1)
    lo, hi = np.floor(knots).astype(int), np.ceil(knots).astype(int)
    assert (lo[1:] > hi[:-1]).all() and (np.diff(quantiles, axis=0) >= 0).all()
    values = np.empty_like(order, dtype=float)
    values[:lo[0]], values[hi[-1]+1:] = quantiles[0], quantiles[-1]
    for k, (a,b) in enumerate(zip(lo,hi)):
        values[a:b+1] = quantiles[k]
        if k:
            start = hi[k-1]
            w = np.arange(1,a-start).reshape((-1,) + (1,)*(order.ndim-1))/(a-start)
            values[start+1:a] = quantiles[k-1] + w*(quantiles[k]-quantiles[k-1])
    y = np.empty_like(values)
    np.put_along_axis(y, order, values, axis=0)
    np.testing.assert_allclose(np.quantile(y, LEVELS, axis=0), quantiles, rtol=0, atol=1e-10)
    return y


def align_flu(samples, benchmark):
    """Move each path partway toward the B7/holiday blend at week zero only, then carry that difference forward."""
    order = samples[:,:1].argsort(axis=0,kind='stable')
    x = samples.copy()
    x[:,:,0] = np.floor(x[:,:,0].clip(min=0)+.5)
    x[:,:,1] = x[:,:,1].clip(0,.25)
    q = np.quantile(x[:,:1], LEVELS, axis=0)
    q[:,:,0] = np.floor(q[:,:,0]+.5)
    q = (q + benchmark[:,:1])/2
    q[:,:,0] = np.floor(q[:,:,0]+.5)
    anchor = match_ranks(order, q)
    anchor[:,:,0] = np.floor(anchor[:,:,0]+.5)
    shifted = x + (anchor - x[:,:1])
    shifted[:,:,0] = shifted[:,:,0].clip(min=0)
    shifted[:,:,1] = shifted[:,:,1].clip(0,.25)
    shifted[:,0] = anchor[:,0]
    return shifted


def flu_weekly(original, holiday, members, hub):
    def read(path):
        return pd.read_csv(path,dtype={'location':str,'output_type_id':str},float_precision='round_trip')
    left, right = read(original), read(holiday)
    keys = list(left.columns.drop('value'))
    assert left[keys].equals(right[keys]) and not left.duplicated(keys).any()
    assert left.output_type.eq('quantile').all() and len(left)==52*4*2*23
    baseline = left.copy()
    counts = baseline.target.eq('wk inc flu hosp')
    baseline['value'] = (left.value + right.value)/2
    baseline.loc[counts,'value'] = np.floor(baseline.loc[counts,'value']+.5)
    fips = pd.read_csv(Path(hub)/'auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location
    targets = ['wk inc flu hosp','wk inc flu prop ed visits']
    ref = baseline.reference_date.iloc[0]
    dates = pd.date_range(ref,periods=4,freq='7D').strftime('%Y-%m-%d')
    q = baseline.assign(output_type_id=baseline.output_type_id.astype(float)).set_index(KEYS).value
    grids = []
    for group in members.values():
        pieces = []
        for folder in group:
            with np.load(Path(folder)/'forecasts.npz') as f:
                assert not f['mask'].any() and list(f['target_names'])==['nhsn_flu_admissions','nssp_flu_proportion']
                np.testing.assert_array_equal(f['target_dates'][0].astype(str), dates)
                if not grids and not pieces:
                    locations = list(fips.loc[f['locations']])
                    index = pd.MultiIndex.from_product([targets,range(4),locations,LEVELS],names=KEYS)
                    anchor = q.loc[index].to_numpy().reshape(2,4,52,23).transpose(3,1,0,2)
                assert list(fips.loc[f['locations']]) == locations
                pieces.append(f['samples'][0])
        assert len(pieces)==8
        shifted = align_flu(np.concatenate(pieces),anchor)
        result = np.quantile(shifted, LEVELS, axis=0)
        result[:,:,0] = np.floor(result[:,:,0]+.5)
        grids.append(result)
    assert len(grids)==2
    # The two rates were evaluated separately. Give their adjusted quantiles equal weight.
    avg = np.mean(grids,axis=0)
    avg[:,:,0] = np.floor(avg[:,:,0]+.5)
    pred = pd.Series(avg.transpose(2,1,3,0).ravel(), index=index)
    final = baseline.copy()
    final['value'] = pred.loc[q.index].to_numpy()
    assert np.isfinite(final.value).all()
    return final, baseline


def blend_ed(table, disease, tree, locations, hub):
    """Average weekly ED quantiles and remap the 200 ED samples with the original rank order."""
    result = table.copy()
    fips = pd.read_csv(Path(hub)/'auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location
    select = result.target.eq(f'wk inc {disease} prop ed visits')
    assert tree.shape == (4,52,23)
    assert set(result.loc[select,'location']) == set(fips.loc[locations])
    indices = {code:i for i, code in enumerate(fips.loc[locations])}
    for (code,h), block in result[select].groupby(['location','horizon']):
        quant = block[block.output_type=='quantile'].sort_values('output_type_id',key=lambda a:a.astype(float))
        samples = block[block.output_type=='sample']
        assert len(samples)==200
        np.testing.assert_array_equal(quant.output_type_id.astype(float), LEVELS)
        li = indices[code]
        q = (quant.value.to_numpy() + tree[h,li])/2
        result.loc[quant.index,'value'] = q
        order = samples.value.to_numpy().argsort(kind='stable')
        result.loc[samples.index,'value'] = match_ranks(order,q)
    assert result.loc[~select].equals(table.loc[~select])
    return result

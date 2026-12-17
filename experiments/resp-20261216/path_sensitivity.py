"""Explore whether the sampled flu model predicts sizeable turns or only small fluctuations."""
from pathlib import Path
import numpy as np
import pandas as pd

from blend_paths import CHANGE, CONTROL, SMOOTH, smooth_orders
from fall import OUT
from refit import path_scores
from seasons import PROBLEM

ROOT = Path('data/experiments/rp16-blend')


def analyze(season):
    blocks = []
    settings = {**SMOOTH,**{f'trend_{k}':(k/8,k/8) for k in [1,2,3,5,6]}}
    for name in [CONTROL,CHANGE]:
        with np.load(ROOT/f'{season}-archived-{name}'/'examples.npz') as f:
            x = f['half_gaps']
            assert x.shape[1:]==(128,4,2,52)
            fixed = {k:f[k] for k in ['truth','mask','dates','targets','locations']}
        blocks.append(path_scores(x,fixed,dict(model=name)))
        if name==CONTROL:
            continue
        # This pilot only has saved rounded values. Confirmation uses all
        # 4,096 continuous template members before mapping to the blend.
        variants = {k:np.empty_like(x) for k in settings}
        for i,z in enumerate(x):
            order = np.argsort(z,axis=0,kind='stable')
            values = np.take_along_axis(z,order,axis=0)
            for k,ix in smooth_orders(order,settings):
                np.put_along_axis(variants[k][i],ix,values,axis=0)
                np.testing.assert_array_equal(np.take_along_axis(variants[k][i],ix,axis=0),values)
        for k,v in variants.items():
            blocks.append(path_scores(v,fixed,dict(model=k)))
    d = pd.concat(blocks,ignore_index=True).query("location!='US'")
    by = d.groupby(['target','ref','location'])
    assert by.model.nunique().eq(len(blocks)).all() and by.size().eq(len(blocks)).all()
    assert by[['large_actual','reversal_actual','interior_actual']].nunique().eq(1).all().all()
    by = d.groupby(['target','model'])
    return by.mean(numeric_only=True).assign(n=by.size(),season=season).reset_index()


if __name__=='__main__':
    result = pd.concat([analyze(season) for season in PROBLEM.folds])
    result.to_csv(OUT/'flu-path-sensitivity.csv',index=False)
    print(result[result.model.isin([CONTROL,CHANGE,*SMOOTH])][['season','target','model','large_prob','large_actual',
          'large_brier','reversal_brier','peak_week_rps','peak_wis','total_wis']].round(4).to_string(index=False))

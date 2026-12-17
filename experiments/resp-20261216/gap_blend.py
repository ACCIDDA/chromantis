"""Compare complete-path forecasters as partners for pooled quantile trees during reporting delays."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blend_paths import margins
from coupling import CASES, tree_quantiles
from ed_trees import forecasts
from fall import OUT
from issue_uncertainty import compare
from refit import weekly
from strict import reference
from transfer_blend import matched_losses


def combination(fixed,ref,trees,network):
    """One decision per issue and location for all four weeks. ED uses the longer tree fits."""
    current = (fixed['age']==0).all(1)[None,:,None,None,:]
    joint = np.where(current,ref['half'],(network+ref['tree'])/2)
    joint[:,:,:,0] = np.floor(joint[:,:,:,0]+.5)
    joint[:,:,:,1] = ((fixed['b7'][:,:,:,1]+network[:,:,:,1])/2+trees['tails'][:,:,:,1])/2
    assert np.isfinite(joint).all() and (np.diff(joint,axis=0)>=0).all()
    return joint


def analyze(study):
    root = Path('data/experiments')/study/'paired'
    names = json.loads((Path(__file__).parent/f'{study}.json').read_text())['candidates']
    rows,changes = [],[]
    for season,view in CASES:
        with np.load(reference('flu',season,view)) as f:
            fixed = dict(f)
        ref = margins(fixed,tree_quantiles(season,view))
        trees = forecasts(season,view,fixed)
        fixed_models = dict(previous=trees['mix'],half=ref['half'],tree=ref['tree'],b7=fixed['b7'])
        issues = []
        for name in [*fixed_models,*[k for k in names if '.weekly.' in k]]:
            if name in fixed_models:
                q,arm = fixed_models[name],name
            else:
                with np.load(root/name/f'flu-{season}-{view}.npz') as f:
                    for key in ('locations','dates','targets'):
                        np.testing.assert_array_equal(f[key],fixed[key])
                    q = combination(fixed,ref,trees,f['q'])
                arm = name.split('.')[-1]
            scores,weeks = weekly(q,fixed,dict(model=name,arm=arm,season=season,inputs=view))
            rows.extend(scores)
            issues.extend(weeks)
        for target,d in pd.concat(issues).groupby('target'):
            pairs = [(a,b) for a in d.arm.unique() if a not in fixed_models
                     for b in ('previous','usual','both','half','tree','b7') if b!=a]
            for metric in ('wis','logwis'):
                if d[metric].notna().all():
                    changes.extend(compare(matched_losses(d,metric),pairs,metric,season=season,
                                           inputs=view,target=target))
    pd.DataFrame(rows).to_csv(OUT/f'{study}-gap-blend.csv',index=False)
    df = pd.DataFrame(changes)
    df.to_csv(OUT/f'{study}-gap-uncertainty.csv',index=False)
    print(df.query("inputs=='archived' and baseline=='previous' and model in ['ed','both']").round(4).to_string(index=False))


if __name__=='__main__':
    analyze(sys.argv[1])

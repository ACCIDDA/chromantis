"""Fresh paired flu trajectories with learned holiday offsets and a January ED adjustment."""
from itertools import product

import numpy as np
import pandas as pd

from christmas import saturday
from fall import OUT
from flu_january import adjust, signals
from issue_uncertainty import compare
from refit import flu_outage, path_scores, sampled_quantiles, weekly


def collect(dest,x,f,info,seeds):
    s = info['season']
    folder = dest/info['model']/s/info['inputs']
    folder.mkdir(parents=True,exist_ok=True)
    assert x.shape[1:]==(4096,4,2,52)
    member = np.random.default_rng(968).choice(4096,128,replace=False)
    late = flu_outage(f)
    if info['inputs']=='archived':
        np.savez_compressed(folder/'examples.npz',samples=x[:,member],late=late,
                            member=member,seeds=seeds,**f)
    # Preserve each draw and change only forecast weeks after New Year's.
    ix = np.flatnonzero(np.isin(f['dates'][:,0],saturday(s[:4])+7*np.arange(5)))
    assert len(ix)==5 and f['mask'][ix].all()
    g = {k:v if k in ('locations','targets') else v[ix] for k,v in f.items()}
    reports = signals(g,s)
    weeks,paths = [],[]
    original = x[ix]
    for strength in (0.,.5,1.):
        draws = original if not strength else adjust(original.swapaxes(0,1),g,s,reports,
            strength=strength,smooth=True,lag=1).swapaxes(0,1)
        np.testing.assert_array_equal(draws[:,:,0],original[:,:,0])
        holiday = g['dates']<=saturday(s[:4])+7
        np.testing.assert_array_equal(draws.swapaxes(1,2)[holiday],original.swapaxes(1,2)[holiday])
        meta = dict(**info,strength=strength)
        _,w = weekly(sampled_quantiles(draws),g,meta)
        weeks.extend(w)
        path = path_scores(draws,g,meta)
        by = path.assign(area=np.where(path.location=='US','US','states')).groupby(['ref','target','area'])
        paths.append(by.mean(numeric_only=True).assign(**meta,n=by.size()).reset_index())
        if strength==1. and info['inputs']=='archived':
            np.savez_compressed(folder/'january.npz',samples=draws[:,member],member=member,seeds=seeds,**g)
    pd.concat(weeks).to_csv(folder/'january-weeks.csv',index=False)
    pd.concat(paths).to_csv(folder/'january-paths.csv',index=False)


def contrasts(df,metrics,january=False):
    for (s,v,t),z in df.groupby(['season','inputs','target']):
        z = z.copy()
        z[['rate','decoder','gap','offset']] = z.model.str.split('.',expand=True)
        z['ref'] = pd.to_datetime(z.ref)
        if january:
            z['offset'] += '.'+z.strength.map({0.:'no',.5:'half',1.:'full'})
            pairs = [('relative.full','relative.no'),('relative.half','relative.no'),
                     ('relative.full','baseline.full'),('relative.full','baseline.no')]
        else:
            pairs = [('relative','baseline'),('relative','posthoc')]
        for arm in ['primary',*sorted(z.gap.unique())]:
            d = z[z.gap.isin(['ed','both'])] if arm=='primary' else z[z.gap==arm]
            by = d.groupby(['ref','offset'])
            assert by.size().eq(4 if arm=='primary' else 2).all() and by.n.nunique().eq(1).all()
            means = by[['n',*metrics]].mean().reset_index().rename(columns={'offset':'model'})
            for metric in metrics:
                if means[metric].notna().all():
                    yield from compare(means,pairs,metric,season=s,inputs=v,target=t,gap=arm)


def rank(dest,names,seasons):
    study = dest.parent.name
    prefix = study.removeprefix('rp16-')
    results = []
    for january in (False,True):
        for kind in ('weeks','paths'):
            if january:
                frame = pd.concat(pd.read_csv(dest/name/s/v/f'january-{kind}.csv')
                                  for name,s,v in product(names,seasons,('archived','reported')))
                frame.to_csv(OUT/f'{prefix}-january-{kind}.csv',index=False)
            elif kind=='weeks':
                frame = pd.read_csv(OUT/f'{study}-draws-issues.csv')
            else:
                frame = pd.read_csv(OUT/f'{prefix}-paths.csv')
            if kind=='paths':
                frame = frame[frame.area=='states']
                metrics = ['peak_week_rps','peak_wis','reversal_brier','large_brier']
            else:
                metrics = ['wis','logwis']
            window = 'january' if january else 'season' if kind=='weeks' else 'holiday'
            results.extend(dict(**r,window=window) for r in contrasts(frame,metrics,january))
    pd.DataFrame(results).to_csv(OUT/f'{prefix}-comparisons.csv',index=False)

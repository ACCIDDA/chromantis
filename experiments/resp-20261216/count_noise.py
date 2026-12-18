"""Allow fluctuations around smooth COVID trajectories at fixed weekly quantiles."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from fall import LEVELS, OUT, loss
from trajectory import direction, metrics

METHODS = ['weekly_variation','wider_trend','random_trend']
DRIFTS = ['separate_slope','shared_slope']


def normal(x):
    return ndtri((rankdata(x,axis=0)-.5)/len(x))


def slope_shocks(x,day,offset=0):
    """Increase trend uncertainty in draws already trained with weekly fluctuations.

    Keep the same admission innovations in both arms. ED gets either a
    separate slope or the very same one. Half of slope variance is national.
    """
    assert x.shape[1:]==(4,2,52)
    rng = np.random.default_rng([190621,int(np.datetime64(day,'D').astype(int))])
    z = rng.standard_normal((offset+len(x),1,2,52))[offset:]
    z[...,:-1] = (z[...,:-1]+z[...,[-1]])/np.sqrt(2)
    time = (np.arange(4)-1.5)[:,None,None]
    rank = normal(x)
    values = np.sort(x,axis=0)
    for name,noise in zip(DRIFTS,(z,z[:,:,:1]),strict=True):
        result = np.empty_like(x)
        order = np.argsort(rank+.30*time*noise,axis=0,kind='stable')
        np.put_along_axis(result,order,values,axis=0)
        yield name,result


def perturb(x,day,offset=0,sd=1.5):
    """Add uncertainty inside each member. Neither the weekly samples nor their weights change."""
    assert x.shape[1:]==(4,2,52)
    n = len(x)
    # Use the same innovations when evaluating the full bank and the corresponding seed.
    # One row per member. Last column is the direct US series.
    gen = np.random.default_rng([76144,int(np.datetime64(day,'D').astype(int))])
    z = gen.standard_normal((offset+n,5,52))[offset:]
    counts = x[:,:,0]
    shock = z[:,:4]*np.sqrt(counts+.25)
    shock[:,:,-1] = shock[:,:,:-1].sum(-1)
    values = np.sort(counts,axis=0)
    def restore(v):
        a = np.empty_like(values)
        np.put_along_axis(a,v.argsort(axis=0,kind='stable'),values,axis=0)
        return a
    noisy = restore(counts+sd*shock)
    time = (np.arange(4)-1.5)[:,None]
    initial = normal(counts)
    slope = (initial*time).sum(1,keepdims=True)/5
    # A competing model gives half the slope variance to a national shock.
    drift = z[:,4:5].copy()
    drift[:,:,:-1] = (drift[:,:,:-1]+drift[:,:,[-1]])/np.sqrt(2)
    rank = normal(noisy)
    for name,v in zip(METHODS,(noisy,restore(rank+1.5*slope*time),restore(rank+.375*drift*time)),strict=True):
        result = x.copy()
        result[:,:,0] = v
        yield name,result


def movement(x,y,count):
    """Score the change from the first two forecast weeks to the last two, for all tasks."""
    def diff(z):
        return z[...,2:].mean(-1)-z[...,:2].mean(-1)
    q = np.quantile(diff(x),LEVELS,axis=1).T
    truth = diff(y)
    scale = 1 if count else 100
    return dict(movement_wis=scale*loss(q,truth),
                movement_c50=((q[:,6]<=truth)&(truth<=q[:,-7])).astype(float),
                movement_c90=((q[:,2]<=truth)&(truth<=q[:,-3])).astype(float),
                movement_width90=scale*(q[:,-3]-q[:,2]))


def pilot():
    # Screening used the 128 retained members, a different training seed set
    # and a GRU with 8% training outages. Confirm with 4096 members and fresh seeds.
    root = Path('data/experiments/rp16-resp-trees')
    rows = []
    for season in ('2024-2025','2025-2026'):
        with np.load(root/f'covid-{season}'/'archived-paths.npz') as f:
            x = f['parent']
            y,mask,past = f['truth'],f['mask'],f['past']
            date,age = f['dates'][:,0],f['age'][:,0]
            assert f['locations'][-1]=='US'
        for i,day in enumerate(date):
            take = mask[i,:,0].all(0)&(age[i]==0)
            take[-1] = False
            if not take.any():
                continue
            obs = y[i,:,0].T[take]
            delta = past[i,0,take]
            rise = np.isfinite(delta)
            models = {'usual':x[i]}
            for sd in (.5,1.,1.5,2.):
                for label,z in perturb(x[i],day,sd=sd):
                    if sd==1.5 or label=='weekly_variation':
                        models[f'{label}_{sd}'] = z
            for label,z in models.items():
                np.testing.assert_array_equal(np.sort(z,axis=0),np.sort(x[i],axis=0))
                a = z[:,:,0].transpose(2,0,1)[take]
                d = metrics(a,obs,True).assign(**movement(a,obs,True))
                if rise.any():
                    d.loc[rise,'direction_rps'] = direction(a[rise],obs[rise],delta[rise],True)['direction_rps']
                rows.append(d.assign(season=season,ref=day,model=label))
    by = pd.concat(rows).groupby(['season','model'])
    result = by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.direction_rps.count())
    result.to_csv(OUT/'covid-count-noise-pilot.csv')
    print(result[['movement_c90','movement_wis','direction_rps','peak_week_rps','peak_wis',
                  'large_prob','large_actual','large_brier']].round(4).to_string())


if __name__=='__main__':
    pilot()

"""Change the variation in four-week flu trends within joint draws, fixing every weekly distribution."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from fall import OUT
from trajectory import direction, metrics


def variants(x, grid):
    """Input axes are member, week, target, location. Each adjustment uses only that member's two paths."""
    n = len(x)
    assert x.shape[1:3] == (4,2)
    z = ndtri((rankdata(x,axis=0)-.5)/n)
    values = np.sort(x,axis=0)
    time = (np.arange(4)-1.5)[:,None,None]
    slope = time*(z*time).sum(1,keepdims=True)/5
    deviation = z-z.mean(1,keepdims=True)
    terms = dict(own=slope,other=slope[:,:,::-1],shared=(slope+slope[:,:,::-1])/2,
                 variation=deviation,other_variation=deviation[:,:,::-1],other_level_and_variation=z[:,:,::-1])
    for name,coef in grid:
        order = np.argsort(z+coef*terms[name],axis=0,kind='stable')
        new = np.empty_like(x)
        np.put_along_axis(new,order,values,axis=0)
        yield new


def pilot(folder):
    with np.load(folder/'examples.npz') as f:
        i,l = np.where(f['mask'].all((1,2)) & (f['locations']!='US'))
        obs = f['truth'][i,:,:,l]
        delta = f['past'][i,:,l]
        raw = f['ed_paths'][i,:,:,:,l].transpose(1,2,3,0)
    rising = np.isfinite(delta).any(-1)
    actual = obs[:,:,0].argmax(1)-obs[:,:,1].argmax(1)
    grid = [('own',0.)]+[(mode,c) for mode in ['own','other','shared','variation',
            'other_variation','other_level_and_variation'] for c in [-.25,.1,.25,.5,1.]]
    for (mode,coef),draws in zip(grid,variants(raw,grid),strict=True):
        if not coef:
            np.testing.assert_array_equal(draws,raw)
        x = draws.transpose(3,0,1,2)
        w = x.argmax(2)
        lag = w[:,:,0]-w[:,:,1]
        s = sum(((lag<=j).mean(1)-(actual<=j))**2 for j in range(-3,3))
        same = (lag==0).mean(1)
        ev = dict(lag=s.mean(),lag_rise=s[rising].mean(),same=((same-(actual==0))**2).mean(),
                  same_prob=same.mean(),same_actual=(actual==0).mean(),n=len(obs))
        for c,target in enumerate(['admissions','ed']):
            t = np.isfinite(delta[:,c])
            stat = direction(x[t,:,:,c],obs[t,:,c],delta[t,c],c==0)
            ev[target+'_direction'] = stat['direction_rps'].mean()
            p = metrics(x[:,:,:,c],obs[:,:,c],c==0)
            for k in ['peak_week_rps','peak_wis','large_brier']:
                ev[target+'_'+k] = p[k].mean()
        season,rate = folder.name.split('-archived-')
        yield dict(season=season,rate=rate,mode=mode,coef=coef,**ev)


if __name__=='__main__':
    root = Path('data/experiments/rp16-flu-delays/rises')
    folders = sorted(root.glob('*-archived-*'))
    assert len(folders)==4
    pd.DataFrame([r for folder in folders for r in pilot(folder)]).to_csv(OUT/'flu-rank-pilot.csv',index=False)

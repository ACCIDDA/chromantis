"""Generate paired synthetic signals for encoder pretraining. No observed epidemic data."""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.model.geographic import COORDINATES

DEST = Path('data/processed/flu-waves-20261216.npz')


def make_panel(seed=1637):
    rng = np.random.default_rng(seed)
    pop = pd.read_csv('data/metadata/locations.csv').set_index('abbreviation').population.drop(['US','PR'])
    assert len(pop)==51 and set(pop.index)<=COORDINATES.keys()
    s,n = 96,len(pop)
    t = np.arange(52)[None,:,None]
    # Use a common July–June calendar for every independent curve. Week 25 is December 25.
    days = np.datetime64('2021-07-03') + 7*np.arange(52)
    style = np.arange(s)[:,None,None]%3
    winter = rng.uniform(23,29,(s,1,1))
    varied = np.where(style==1,rng.uniform(29,34,(s,1,1)),rng.uniform(16,21,(s,1,1)))
    # A smooth, independently drawn timing shift over space for each peak and season.
    lat,lon = np.deg2rad([COORDINATES[k] for k in pop.index]).T
    xyz = np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],1)
    dist = np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)*6371
    chol = np.linalg.cholesky(np.exp(-.5*(dist/800)**2)+.12*np.eye(n))
    offsets = (rng.normal(size=(2,s,1,n))@chol.T*2.4).clip(-5,5)
    delta = rng.uniform(10,15,(s,1,1))
    weight = rng.uniform(.7,1.5,(s,1,1))
    height = rng.lognormal(0,.45,(2,s,1,1))*rng.lognormal(0,.22,(2,s,1,n))
    rise = rng.uniform(1.7,3.5,(2,s,1,1))
    fall = rng.uniform(2.1,4.5,(2,s,1,1))
    lag = rng.uniform(0,1.5,(s,1,n))
    noise = rng.lognormal(0,.14,(2,s,52,n))*rng.lognormal(0,.08,(1,s,52,1))
    # Reuse exactly the same variation and missing cells across the three treatments.
    missing = rng.random((s,52,2,n+1))<.035
    population = pop.to_numpy()
    panel = dict(days=days,locations=np.array([*pop.index,'US']),style=style.ravel())
    for key in ['winter_pair','varied_pair','async_pair']:
        peak = winter if key=='winter_pair' else varied
        curves = []
        for j in range(2):
            x = np.zeros((s,52,n))
            for k in range(2):
                center = peak+k*delta+(offsets[k] if key=='async_pair' else 0)
                d = t-center-(lag if j==0 else 0)
                wave = height[k]*np.exp(-.5*(d/np.where(d<0,rise[k],fall[k]))**2)
                if k:
                    wave *= (style==2)*(key!='winter_pair')*weight
                x += wave
            v = (.005+x)*noise[j]
            # A noisy rate and a leading share. The national value is population weighted.
            v = v if j==0 else .08*v/(1+.08*v)
            v = np.concatenate([v,np.average(v,axis=2,weights=population)[...,None]],axis=2)
            if j==0:
                v = v**.25
                v /= np.quantile(v,.95,axis=(0,1))
            else:
                v = np.log(v/(1-v))
                v = (v-v.mean((0,1)))/v.std((0,1))
            curves.append(v)
        pair = np.stack(curves,2).astype('float32')
        pair[missing] = np.nan
        panel[key] = pair
    return panel


if __name__=='__main__':
    import sys
    confirm = '--confirm' in sys.argv
    panel = make_panel(1739 if confirm else 1637)
    target = DEST.with_name('flu-waves-confirm-20261216.npz') if confirm else DEST
    np.savez_compressed(target,**panel)
    for key in ('winter_pair','varied_pair','async_pair'):
        x = panel[key][:,:,0,:-1]
        when = np.nanargmax(x,axis=1)
        print(key, x.shape, 'peak week percentiles',np.percentile(when,[10,50,90]),
              'mean within-season SD',when.std(1).mean().round(2))

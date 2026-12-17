"""Do clinical positivity changes or A/B composition add to local, neighbor and national trends?"""
from itertools import product
import sys

import numpy as np
import pandas as pd

import trees
from clinical import CACHE, OUT
from fall import scores
from issue_uncertainty import compare
from trees import BAGS, GRID, P, S, PANEL, VIEWS, STEPS, cv, load, forecast_labels

RATES = [.04,.10]
# Every new arm has the same four missingness flags. Only the signal values change.
ARMS = dict(mask=[],positivity=[0,1],composition=[2,3],both=[0,1,2,3])
JOBS = list(product(ARMS,P.folds,BAGS,RATES))


def features(lab,dates,locations,allowed=None):
    issues = dates[:,0].astype('datetime64[D]')-3
    ix = np.searchsorted(lab['issues'],issues)
    np.testing.assert_array_equal(lab['issues'][ix],issues)
    np.testing.assert_array_equal(lab['states'],locations[:-1])
    assert locations[-1]=='US'
    ref = lab['reference'][ix,-4:-1].astype('datetime64[D]')
    np.testing.assert_array_equal(ref,issues[:,None]-[25,18,11])
    # The most recent Saturday has no lab releases by Wednesday. Use the latest
    # eligible Saturday and changes over two weeks. Recompute after fold masking.
    keep = np.isin(ref,allowed) if allowed is not None else np.ones_like(ref,dtype=bool)
    values = []
    for key in ['positivity','a_share']:
        x = np.where(keep[:,:,None],lab[key][ix,-4:-1],np.nan)
        values.extend([x[:,-1],x[:,-1]-x[:,0]])
    raw = np.stack(values,axis=-1).astype('float32')
    # State lab files have no national row. Do not synthesize one from partial coverage.
    raw = np.pad(raw,((0,0),(0,1),(0,0)),constant_values=np.nan)
    return np.concatenate([np.isfinite(raw),np.nan_to_num(raw)],axis=-1)[:,None,None]


def prepare():
    panel = load(PANEL)
    with np.load(CACHE/'wednesday.npz') as lab:
        for season in P.folds:
            train = forecast_labels(P,S,cv.fold(panel,P,S,season).train)
            roles = cv.week_roles(panel['dates'],P,S,season)
            allowed = panel['dates'][np.isin(roles,['fit','validation'])].astype('datetime64[D]')
            dates = np.array([e['target_dates'] for e in train],dtype='datetime64[D]')
            mask = np.stack([e['target_available'] for e in train]).astype(bool)
            y = np.stack([e['target_values'] for e in train])
            assert np.isin(dates[mask.any((2,3))],allowed).all()
            lab_features = features(lab,dates,train[0]['locations'],allowed)
            x = np.broadcast_to(lab_features,(*mask.shape,8))[mask]
            with np.load(trees.ROOT/f'{season}-test.npz') as test:
                z = features(lab,test['dates'],test['locations'])
                # Prove the extra rows match the exact label order of each cached fit.
                for bag in BAGS:
                    with np.load(trees.ROOT/f'{season}-train-{bag}.npz') as t:
                        np.testing.assert_allclose(t['level'],((y/test['unit'])**.25)[mask])
                        assert len(t['X'])==len(x) and test['archived'].shape[0]==len(z)
            np.savez_compressed(CACHE/f'{season}-features.npz',train=x,test=z)
            print(season,x.shape,z.shape,'value support',x[:,:4].mean(0).round(3))


def index(season,bag,rate):
    return trees.JOBS.index((season,bag,GRID.index(('change',7,rate))))


def fit(i):
    arm,season,bag,rate = JOBS[i]
    with np.load(CACHE/f'{season}-features.npz') as data:
        cols = [0,1,2,3]+[k+4 for k in ARMS[arm]]
        extra = [data[k][...,cols] for k in ['train','test']]
    trees.fit(index(season,bag,rate),extra,CACHE/arm)


def predictions(season,arm,cache=CACHE):
    root = trees.ROOT if arm=='original' else cache/arm
    pool = []
    for rate in RATES:
        q = 0.
        for bag in BAGS:
            with np.load(root/f'pred-{index(season,bag,rate)}.npz') as pred:
                q = q + pred['q'].astype(float)/len(BAGS)
        for step,z in zip(STEPS,q):
            yield (rate,step),z
            if step in (140,260):
                pool.append(z)
    yield ('pooled',0),np.mean(pool,axis=0)


def rank():
    rows,issues = [],[]
    for season in P.folds:
        with np.load(trees.ROOT/f'{season}-test.npz') as f, np.load(CACHE/f'{season}-features.npz') as lab:
            active = lab['test'][:,0,0,:,:4].all(-1)
            for arm in ['original',*ARMS]:
                for (rate,step),raw in predictions(season,arm):
                    q = raw.copy()
                    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
                    q[:,:,:,1] = q[:,:,:,1].clip(0,.25)
                    for c,target in enumerate(f['targets']):
                        valid = f['mask'][:,:,c]
                        i,h,l = np.nonzero(valid)
                        state = f['locations'][l]!='US'
                        y = f['truth'][:,:,c][valid]
                        present = active[i,l]
                        fresh = (f['age'][i,:,l]==0).all(1)
                        groups = dict(states=state,US=~state,available=state&present,missing=state&~present,
                                      fresh=state&fresh,gap=state&~fresh,later=state&(h>=2),current=state&(h==0))
                        for v,view in enumerate(VIEWS):
                            stat = scores(q[v,:,:,c][valid],y,c==0)
                            meta = dict(season=season,target=target,inputs=view,model=arm,rate=rate,step=step)
                            for name,take in groups.items():
                                if take.any():
                                    rows.append(dict(**meta,group=name,n=take.sum(),**stat[take].mean().to_dict()))
                            if rate=='pooled':
                                by = stat[state].assign(ref=f['dates'][i[state],0],n=1).groupby('ref')
                                issues.append(by.agg(n=('n','sum'),wis=('wis','mean')).reset_index().assign(**meta))
    d = pd.DataFrame(rows)
    base = pd.read_csv(OUT/'flu-trees.csv')
    orig = d[(d.model=='original')&(d.group=='states')&(d.step!=0)].copy()
    orig['model'] = [f'change-7-{r}-{s}' for r,s in zip(orig.rate,orig.step)]
    check = orig.merge(base[base.group=='all'],on=['model','target','season','inputs'],validate='1:1')
    assert len(check)==len(orig)
    np.testing.assert_allclose(check[['n_x','wis_x']],check[['n_y','wis_y']])
    d.to_csv(OUT/'flu-lab-trees.csv',index=False)
    tests = [('mask','original'),('positivity','mask'),('composition','mask'),('both','mask'),
             ('both','positivity'),('both','original')]
    uncertainty = []
    for (season,target,view),g in pd.concat(issues).groupby(['season','target','inputs']):
        uncertainty.extend(compare(g,tests,season=season,target=target,inputs=view))
    pd.DataFrame(uncertainty).to_csv(OUT/'flu-lab-trees-uncertainty.csv',index=False)
    print(d[(d.rate=='pooled')&(d.group=='states')].pivot(index=['season','target','inputs'],
          columns='model',values='wis').round(4).to_string())


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        prepare()
    elif action=='fit':
        fit(int(sys.argv[2]))
    elif action=='rank':
        rank()
    else:
        todo = [i for i,(arm,s,b,r) in enumerate(JOBS) if not (CACHE/arm/f'pred-{index(s,b,r)}.npz').exists()]
        print(len(JOBS),'pooled tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

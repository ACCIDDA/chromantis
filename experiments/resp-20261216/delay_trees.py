"""Flu change trees with slower ED reports in training and a longer boosting schedule."""
from itertools import product
import sys

import numpy as np
import pandas as pd

import trees
from blend_paths import margins
from coupling import tree_quantiles
from fall import LEVELS, OUT
from issue_uncertainty import compare
from refit import weekly
from strict import DEST
from trees import P, VIEWS, PANEL, load, training, predict

ROOT = trees.ROOT.with_name('rp16-delay-trees')
STEPS = (140,260,520,900)
RATES = (.04,.10)
ARMS = ('usual','delay')
BAGS = range(8)
JOBS = list(product(P.folds,ARMS,BAGS,RATES))


def prepare(season):
    ROOT.mkdir(exist_ok=True,parents=True)
    panel = load(PANEL)
    with np.load(trees.ROOT/f'{season}-test.npz') as test:
        for first in (0,4):
            normal = training(panel,season,seed=704+first)
            delayed = training(panel,season,seed=704+first,ed_delay=True)
            for a,b in zip(normal,delayed,strict=True):
                j,unit,base = a
                k,other,late = b
                assert j==k
                for v in (unit,other):
                    np.testing.assert_array_equal(v,test['unit'])
                for key in ('level','weight'):
                    np.testing.assert_array_equal(base[key],late[key])
                # History column 8 is the latest week. No other original observation changes.
                u,v = base['X'],late['X']
                np.testing.assert_array_equal(u[:,3:8],v[:,3:8])
                ed = u[:,23]==1
                np.testing.assert_array_equal(u[:,23],v[:,23])
                changed = np.isfinite(u[:,8]) & ~np.isfinite(v[:,8])
                assert changed.any() and ed[changed].all() and (v[changed,1]>0).all()
                np.testing.assert_array_equal(u[~changed,8],v[~changed,8])
                print(season,j+first,'additional delayed ED rows',changed.sum(),'of',ed.sum(),flush=True)
                for arm,data in zip(ARMS,(base,late)):
                    path = ROOT/f'{season}-{arm}-{first+j}.npz'
                    np.savez(path.with_suffix('.tmp.npz'),**data)
                    path.with_suffix('.tmp.npz').replace(path)
            assert k==3


def fit(index):
    season,arm,bag,rate = JOBS[index]
    with np.load(ROOT/f'{season}-{arm}-{bag}.npz') as train, np.load(trees.ROOT/f'{season}-test.npz') as test:
        x = train['X']
        z = np.stack([test[v] for v in VIEWS])
        base = np.stack([test[v+'_anchor'] for v in VIEWS])
        q = predict(x,train['level']-train['anchor'],train['weight'],z.reshape(-1,x.shape[1]),
                    7,rate,704+bag,STEPS)
        q = q.reshape(len(STEPS),*base.shape,len(LEVELS))
        q = (q+base[...,None]).clip(min=0)**4 * test['unit'][...,None]
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q.astype('float32'))
        path.with_suffix('.tmp.npz').replace(path)
        print(index,season,arm,bag,rate,q.shape)


def models(season,view,fixed):
    # Compare longer training against the original stopping rule on each new set
    # of simulated histories. Use the same paired four season-weight choices twice.
    yield from margins(fixed,tree_quantiles(season,view)).items()
    for arm in ARMS:
        blocks = []
        for first in (0,4):
            pooled = 0.
            for rate in RATES:
                q = 0.
                for bag in range(first,first+4):
                    idx = JOBS.index((season,arm,bag,rate))
                    with np.load(ROOT/f'pred-{idx}.npz') as f:
                        q = q + f['q'][:,VIEWS.index(view)].astype(float)/4
                pooled = pooled + q/len(RATES)
                for step,z in zip(STEPS,q):
                    yield f'{arm}-{first}-{rate}-{step}',margins(fixed,z)['tree']
            blocks.append(pooled)
        for label,block in [('first',blocks[0]),('second',blocks[1]),('all',np.mean(blocks,axis=0))]:
            for budget,z in [('short',block[:2]),('long',block[2:])]:
                forecast = margins(fixed,z.mean(0))
                for key in ('tree','half_gaps'):
                    yield f'{arm}-{label}-{budget}-{key}',forecast[key]


def rank():
    rows,uncertainty = [],[]
    for season,view in product(P.folds,VIEWS):
        with np.load(DEST/view/f'flu-{season}.npz') as f, np.load(trees.ROOT/f'{season}-test.npz') as test:
            fixed = dict(f)
            for key in ('dates','mask','truth','age','targets','locations'):
                np.testing.assert_array_equal(fixed[key],test[key])
        issues = []
        for name,q in models(season,view,fixed):
            r,w = weekly(q,fixed,dict(model=name,season=season,inputs=view))
            rows.extend(r)
            if '-all-' in name or name in ['tree','half','half_gaps']:
                issues.extend(w)
        pairs = []
        for key in ['tree','half_gaps']:
            for a,b in [('delay-long','usual-long'),('delay-short','usual-short'),
                        ('delay-long','delay-short'),('usual-long','usual-short'),
                        ('delay-long','usual-short')]:
                pairs.append((a.replace('-','-all-')+'-'+key,b.replace('-','-all-')+'-'+key))
            for arm in ARMS:
                pairs.extend((f'{arm}-all-long-{key}',m) for m in [key,'half'])
        for target,g in pd.concat(issues).groupby('target'):
            for metric in ['wis','logwis']:
                if g[metric].notna().all():
                    uncertainty.extend(compare(g,pairs,metric,season=season,inputs=view,target=target))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/'flu-delay-trees.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/'flu-delay-trees-uncertainty.csv',index=False)
    print(data.query("inputs=='archived' and group=='states'").pivot(
        index='model',columns=['season','target'],values='wis').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(P.folds[int(sys.argv[2])])
    elif sys.argv[1]=='fit':
        fit(int(sys.argv[2]))
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').exists()]
        print(len(JOBS),'flu delay tree fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

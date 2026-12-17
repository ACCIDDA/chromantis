"""Does keeping both versions of every training week help when the newest flu ED report is late?"""
from itertools import product
import sys

import numpy as np
import pandas as pd

import ed_mask
import ed_trees as ed
import trees
from fall import OUT, LEVELS
from fall_inputs import SEASON
from issue_uncertainty import compare

ROOT = ed.ROOT.with_name('rp16-ed-pairs')
SEASONS = [*trees.P.folds,SEASON]
ARMS = ['usual','random','paired']
VIEWS = {SEASONS[0]:trees.VIEWS,SEASONS[1]:(*trees.VIEWS,'withheld'),SEASON:('archived',)}
SIZE = {s:5 if s==SEASON else 4 for s in SEASONS}
JOBS = [(s,a,b,r) for s in SEASONS for b,r,a in product(range(2*SIZE[s]),ed.RATES,ARMS)]


def prepare(s):
    ROOT.mkdir(exist_ok=True,parents=True)
    if s==SEASON:
        problem = ed.fall_trees.P
        with np.load(ed.fall_trees.ROOT/'test.npz') as f:
            x,anchor,unit = f['X'][None],f['anchor'][None],f['unit']
    else:
        problem = trees.P
        with np.load(trees.ROOT/f'{s}-test.npz') as f:
            x = np.stack([f[v] for v in trees.VIEWS])
            anchor = np.stack([f[v+'_anchor'] for v in trees.VIEWS])
            unit = f['unit']
        if s==ed_mask.S:
            with np.load(ed_mask.ROOT/'test.npz') as f:
                np.testing.assert_array_equal(f['X'][0],x[trees.VIEWS.index('archived')])
                x = np.concatenate([x,f['X'][1:]])
                anchor = np.concatenate([anchor,f['anchor'][1:]])
    assert len(x)==len(VIEWS[s])
    panel = trees.load(trees.PANEL)
    for start in [0,SIZE[s]]:
        sets = [trees.training(panel,s,problem,seed=800+start,ed_delay=h) for h in [False,True,'all']]
        for j,group in enumerate(zip(*sets,strict=True)):
            for k,u,d in group:
                assert k==j
                np.testing.assert_array_equal(u,unit)
                for key in ['weight','level']:
                    np.testing.assert_array_equal(d[key],group[0][2][key])
            usual,random,late = (v[2] for v in group)
            observed = np.isfinite(usual['X'][:,8]) & (usual['X'][:,23]==1)
            assert 0<np.isnan(random['X'][observed,8]).sum()<observed.sum()
            assert np.isnan(late['X'][observed,8]).all()
            # Two rows at half weight per label. Double minimum leaf size as well.
            paired = {k:np.concatenate([usual[k],late[k]]) for k in usual}
            paired['weight'] *= .5
            for arm,data in zip(ARMS,[usual,random,paired]):
                np.savez(ROOT/f'{s}-{arm}-{j+start}.npz',**data)
        assert j+1==SIZE[s]
    path = ROOT/f'{s}-test.npz'
    np.savez(path.with_suffix('.tmp.npz'),X=x,anchor=anchor,unit=unit)
    path.with_suffix('.tmp.npz').replace(path)


def fit(index):
    s,arm,bag,rate = JOBS[index]
    with np.load(ROOT/f'{s}-{arm}-{bag}.npz') as train, np.load(ROOT/f'{s}-test.npz') as test:
        x,a = train['X'],test['anchor']
        q = trees.predict(x,train['level']-train['anchor'],train['weight'],test['X'].reshape(-1,x.shape[1]),
                          7,rate,800+bag,ed.STEPS,min_leaf=200 if arm=='paired' else 100)
        q = q.reshape(len(ed.STEPS),*a.shape,len(LEVELS))
        q = ((q+a[...,None]).clip(min=0)**4*test['unit'][...,None]).astype('float32')
        assert np.isfinite(q).all() and (np.diff(q,axis=-1)>=0).all()
        path = ROOT/f'pred-{index}.npz'
        np.savez_compressed(path.with_suffix('.tmp.npz'),q=q)
        path.with_suffix('.tmp.npz').replace(path)
        print(index,s,arm,bag,rate,q.shape)


def inputs(s,v):
    if v=='withheld':
        with np.load(ed.reference('flu',s)) as f, np.load(ed_mask.ROOT/'test.npz') as test:
            fixed,past,current = dict(f),test['past'],test['current']
        runs = [ed_mask.ROOT/f'pred-{i}.npz' for i in range(ed_mask.N)]
        for name,paths in [('b7',runs[:24]),('holidays',runs[24:32])]:
            fixed[name] = ed_mask.read_model(paths,fixed['dates'][:,0],fixed['locations'],fixed['targets'])
        draws = ed.draw_bank(runs[32:],fixed,'archived',continuous=True)
        fixed['mask'] &= current[:,None,None,:]
        # Availability strata refer to the original archive in this diagnostic.
        return fixed,draws,past
    path = ed.benchmark('flu',v) if s==SEASON else ed.reference('flu',s,v)
    with np.load(path) as f:
        fixed = dict(f)
    return fixed,*ed.template(s,v,fixed)


def forecasts(s,v,fixed,checks):
    half = (fixed['b7']+fixed['holidays'])/2
    half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
    models = {'half':half}
    for arm in ARMS:
        z = []
        for b,r in product(range(2*SIZE[s]),ed.RATES):
            with np.load(ROOT/f'pred-{JOBS.index((s,arm,b,r))}.npz') as f:
                z.append(f['q'][:,VIEWS[s].index(v)])
        z = np.stack(z).reshape(2,SIZE[s],len(ed.RATES),*z[0].shape).mean(axis=1,dtype=float)
        def blend(q):
            return ed.combine_ed(dict(half=half,half_gaps=half),(q[:2].mean(0),q[2:].mean(0)),
                                 fixed['age'],False)['mix']
        models[arm] = blend(z.mean((0,1)))
        for b,j in product(range(2),range(len(ed.RATES))):
            q = blend(z[b,j])
            mask = fixed['mask'][:,:,1] & (fixed['locations']!='US')
            from fall import scores
            stats = scores(q[:,:,:,1][:,mask].T,fixed['truth'][:,:,1][mask],False)
            checks.append(dict(season=s,inputs=v,model=arm,replicate=b,rate=ed.RATES[j],
                               n=len(stats),**stats.mean().to_dict()))
    # Keep each median. Let the wider of the two training methods set the outer 5% on each side.
    q = models['paired'].copy()
    q[:3] = np.minimum(q[:3],models['usual'][:3])
    q[-3:] = np.maximum(q[-3:],models['usual'][-3:])
    models['outer'] = q
    models['average'] = (models['usual']+models['paired'])/2
    return models


def rank():
    summary,tests,checks = [],[],[]
    pairs = [(m,b) for m in ('random','paired','average','outer') for b in ('half','usual')]
    pairs.extend([('usual','half'),('paired','random'),('outer','paired')])
    for s in SEASONS:
        for v in VIEWS[s]:
            fixed,x,past = inputs(s,v)
            meta = dict(season=s,inputs=v)
            models = forecasts(s,v,fixed,checks)
            d = ed.evaluate_paths(fixed,models,x,past,ROOT/f'{s}-{v}',s!=SEASON)
            del x
            issues = []
            for name,q in models.items():
                rows,weeks = ed.weekly(q,fixed,dict(model=name,**meta))
                summary.extend(r for r in rows if r['target']==ed.TARGET)
                issues.append(weeks[1])
            paths = d[d.location!='US']
            for metric in ('wis','direction_rps','peak_week_rps','peak_wis','large_brier'):
                if metric=='wis':
                    a = pd.concat(issues)
                else:
                    g = paths.dropna(subset=[metric]).groupby(['ref','model'])
                    a = g[metric].mean().to_frame().assign(n=g.size()).reset_index()
                dates = pd.date_range(fixed['dates'][0,0],fixed['dates'][-1,0],freq='7D')
                idx = pd.MultiIndex.from_product([dates,models.keys()],names=['ref','model'])
                a = a.set_index(['ref','model']).reindex(idx,fill_value=0).reset_index()
                n = (a.n>0).sum()//len(models)
                if n>4:
                    for row in compare(a,pairs,metric,**meta):
                        tests.append(dict(row,issues=n))
            print(s,v,'scored',flush=True)
    data = pd.DataFrame(summary)
    data.to_csv(OUT/'flu-ed-pairs.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'flu-ed-pairs-replicates.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'flu-ed-pairs-uncertainty.csv',index=False)
    print(data.query("group=='states'").pivot(index=['season','inputs'],columns='model',values='wis').round(5))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(SEASONS[int(sys.argv[2])])
    elif sys.argv[1]=='fit':
        fit(int(sys.argv[2]))
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i in range(len(JOBS)) if not (ROOT/f'pred-{i}.npz').is_file()]
        print(len(JOBS),'paired flu training conditions,',len(todo),'remaining')
        print(','.join(map(str,todo)))

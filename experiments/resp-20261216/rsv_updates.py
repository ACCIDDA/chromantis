"""Replay one missing RSV release on the same 67 Wednesdays with fresh seeds.

Primary test compares a 50/50 change-tree and GRU blend when the archive
supplies revisions through week -2 with the identical blend seeing no
updates. Benchmark against trees on the same data and extension of the
prior forecast. Score all margins on the same intact neural member order
within each archive. No extrapolated order from the earlier run is assumed.
"""
from itertools import product
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from fall import OUT
from issue_uncertainty import compare
from refit import path_scores, weekly
from rsv_carry import extend
import rsv_frozen as pilot
from rsv_mix import inputs, mixtures, NAMES, ROOT as NET

DEST = NET.with_name('rp16-rsv-updates')
CASES = [case for case in pilot.CASES if len(case)==3]+list(product(pilot.PROBLEM.folds,NAMES))


def histories(ep,ix,frozen):
    revised = []
    for i in ix:
        e = ep[i].copy()
        assert not e['filled'].any() and not e['known_final'].any()
        for k in ('available','values','filled','known_final'):
            e[k] = e[k].copy()
            e[k][-1] = 0
        assert e['available'][-2,0].all()
        revised.append(e)
    return dict(frozen=frozen[1],revised=revised)


def audit(season,ep):
    # For actual delays, count revisions and any changes in availability
    # over the 11 calendar weeks shared by consecutive archives.
    with np.load(pilot.reference('rsv',season)) as z:
        age = z['age'][:,0,0]
    rows = []
    for i in np.flatnonzero(age>0):
        a,b = ep[i-1],ep[i]
        assert a['context_dates'][1:]==b['context_dates'][:-1]
        previous,current = a['available'][1:],b['available'][:-1]
        changed = (a['values'][1:]!=b['values'][:-1]) & previous & current
        for c,t in enumerate(b['target_names']):
            rows.append(dict(season=season,ref=b['target_dates'][0],target=t,age=age[i],
                             changes=changed[:,c].sum(),common=(previous&current)[:,c].sum(),
                             availability=(previous!=current)[:,c].sum()))
    pd.DataFrame(rows).to_csv(DEST/f'{season}-audit.csv',index=False)


def rank():
    rows,weeks,paths,tests = [],[],[],[]
    pd.concat(pd.read_csv(DEST/f'{s}-audit.csv') for s in pilot.PROBLEM.folds).to_csv(
        OUT/'rsv-updates-audit.csv',index=False)
    for season in pilot.PROBLEM.folds:
        fixed,tree = inputs(season,'archived')
        with np.load(DEST/f'{season}-test.npz') as z:
            ix = z['ix']
        with np.load(pilot.ROOT/f'{season}-weekly.npz') as z:
            np.testing.assert_array_equal(ix,z['ix'])
            check = z['tree1']
        f = {k:fixed[k][ix] for k in ('dates','mask','truth')}
        f.update(targets=fixed['targets'],locations=fixed['locations'])
        np.testing.assert_array_equal(f['dates'][:,:3],fixed['dates'][ix-1,1:])
        tree_pair = pilot.trees(season,DEST)
        np.testing.assert_array_equal(tree_pair[0],check)
        for name in NAMES:
            with np.load(NET/'paired'/name/f'rsv-{season}-archived.npz') as data:
                for k in ('dates','targets','locations'):
                    np.testing.assert_array_equal(fixed[k],data[k])
                old = mixtures(fixed,data['q'],tree)['split'][:,ix-1]
            carry = extend(old,1,True)
            for view,t in zip(('frozen','revised'),tree_pair,strict=True):
                with np.load(pilot.result(CASES.index((season,name)),DEST)) as z:
                    order = z['order'+view]
                    f.update(age=z['age'+view],past=z['past'+view])
                    equal = pilot.rounded((t+z['q'+view])/2)
                for label,q in dict(tree=t,equal=equal,carry=carry,blend=pilot.rounded((equal+carry)/2)).items():
                    info = dict(season=season,network=name,model=view+'_'+label)
                    r,w = weekly(q,f,info)
                    rows.extend(r)
                    weeks.extend(w)
                    x = np.stack([match_quantiles(order[i],q[:,i]) for i in range(len(ix))])
                    d = path_scores(x,f,info)
                    paths.append(d[d.location!='US'])
                    del x
    pd.DataFrame(rows).to_csv(OUT/'rsv-updates-weekly.csv',index=False)
    keys = ['season','target','network','model']
    by = pd.concat(paths).groupby(keys)
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'rsv-updates-paths.csv')
    for (season,t),d in pd.concat(weeks).groupby(keys[:2]):
        by = d.groupby(['ref','model'])
        assert by.size().eq(len(NAMES)).all() and by.n.nunique().eq(1).all()
        dates = pd.date_range(d.ref.min(),d.ref.max(),freq='7D')
        idx = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
        means = by[['n','wis','logwis']].mean().reindex(idx,fill_value=0).reset_index()
        pairs = [('revised_equal','frozen_equal'),('revised_tree','frozen_tree')]
        for v in ('frozen_','revised_'):
            pairs.extend([(v+'equal',v+'tree'),(v+'carry',v+'equal'),(v+'blend',v+'equal')])
        for metric in ('wis','logwis'):
            if means[metric].notna().all():
                for row in compare(means,pairs,metric,season=season,target=t):
                    tests.append(dict(row,issues=d.ref.nunique()))
    pd.DataFrame(tests).to_csv(OUT/'rsv-updates-uncertainty.csv',index=False)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='prepare':
        season = pilot.PROBLEM.folds[int(sys.argv[2])]
        DEST.mkdir(parents=True,exist_ok=True)
        def prepare_inputs(ep,ix,frozen):
            audit(season,ep)
            return histories(ep,ix,frozen)
        pilot.prepare(season,DEST,prepare_inputs)
    elif action=='fit':
        i = int(sys.argv[2])
        case = CASES[i]
        fn = pilot.result(i,DEST)
        data = pilot.tree(*case,dest=DEST) if len(case)==3 else pilot.network(*case,NET,DEST,histories)
        np.savez(fn.with_suffix('.tmp.npz'),**data)
        fn.with_suffix('.tmp.npz').replace(fn)
    elif action=='rank':
        rank()
    else:
        todo = [i for i in range(len(CASES)) if not pilot.result(i,DEST).exists()]
        print(len(CASES),'RSV revision replays,',len(todo),'remaining')
        print(','.join(map(str,todo)))

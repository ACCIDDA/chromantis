"""Can twelve-week paths replace historical continuations during a reporting gap?

Keep all trajectories intact. Pool whole paths from ordinary GRUs and GRUs
trained with smaller histories. Take the same 256 members per seed from each.
At the delayed issue move each member halfway toward the tree distribution
at its own rank. Compare with the earlier four-week GRU plus historical
continuations moved halfway toward the same trees. Only the forward GRUs
alone are chronological. All tree and donor baselines use the other three
seasons, including 2025–26 when testing 2024–25.
"""
from itertools import product
import json
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from chromantis.experiment.planner import read_jobs
from covid_carry import KEEP, P, PREFIX, ROOT, base, trees_by_delay
from extended import twelve
from fall import OUT
from frozen_reports import subset, windows
from issue_uncertainty import compare
from refit import path_scores, sampled_quantiles, weekly
from trajectory import draw_bank, files, round_draws

DEST = ROOT.with_name('rp16-covid-bridge')
CASES = list(product(['long-changes','forward'],P.folds,['base','slow'],['none','joint','pooled']))
KEYS = ['source','season','delay','target']


def samples(source,s,rate,scale,f):
    root = ROOT.with_name('rp16-covid-'+source)
    first = 616 if source=='forward' else 536
    rng = np.random.default_rng(61218)
    pieces = []
    for size in (['none','joint'] if scale=='pooled' else [scale]):
        job, = [j for j in read_jobs(root) if j['name']==PREFIX.format(rate)+size+'-0']
        assert job['seeds']==list(range(first,first+8))
        years = set(P.training_folds)-{s}
        if source=='forward':
            end = P.training_folds.index(s)
            years = set(P.training_folds[end-2:end])
        for path in files(job,s,'reported',root):
            meta = json.loads((path.parents[1]/'manifest.json').read_text())
            assert set(meta['fold']['training_seasons'])==years and meta['held_out_season']==s
        x = draw_bank(files(job,s,'archived',root),twelve(f),'archived',continuous=True)
        if scale!='pooled':
            return x
        member = np.concatenate([rng.choice(512,256,replace=False)+512*j for j in range(8)])
        pieces.append(x[:,member])
        del x
    return np.concatenate(pieces,axis=1)


def collect(dest,source,s,rate,scale):
    dest.mkdir(parents=True,exist_ok=True)
    f = base(s)
    trees = trees_by_delay(s,f)
    x = samples(source,s,rate,scale,f)
    dates = twelve(f)['dates']
    assert x.shape==(len(dates),4096,12,2,52)
    rows,issues,paths = [],[],[]
    member = np.random.default_rng(61217).choice(4096,128,replace=False)
    for delay,q in trees.items():
        observed = delay=='observed'
        ix = np.flatnonzero(f['age'][:,0,0]>0) if observed else windows(f)
        lag = f['age'][ix,0,0] if observed else np.full(len(ix),int(delay))
        origin = ix-lag
        assert origin.min()>=0 and (f['age'][origin,0]==0).all()
        test = subset(f,ix)
        np.testing.assert_array_equal(dates[origin[:,None],lag[:,None]+np.arange(4)],test['dates'])
        raw = np.stack([x[i,:,k:k+4] for i,k in zip(origin,lag)])
        tree = np.stack([match_quantiles(z.argsort(axis=0,kind='stable'),q[:,i]) for i,z in enumerate(raw)])
        saved = {}
        for label,z in [('network',raw.copy()),('half',(raw+tree)/2),('tree',tree)]:
            z = round_draws(z,'covid')
            pred = sampled_quantiles(z)
            if label=='tree':
                np.testing.assert_array_equal(q,pred)
            meta = dict(delay=delay,model=label+'_'+scale,season=s,rate=rate,source=source)
            a,b = weekly(pred,test,meta)
            rows.extend(r for r in a if r['group'] in KEEP)
            issues.extend(b)
            by = path_scores(z,test,meta)
            g = by.assign(area=np.where(by.location=='US','US','states')).groupby(['ref','target','area'])
            paths.append(g.mean(numeric_only=True).assign(n=g.size(),**meta).reset_index())
            if observed:
                saved[label] = z[:,member]
        if observed:
            np.savez_compressed(dest/'observed.npz',member=member,origin=dates[origin,0],**test,**saved)
        del raw,tree,z
        print(delay,len(ix),flush=True)
    pd.DataFrame(rows).to_csv(dest/'weekly.csv',index=False)
    pd.concat(paths).to_csv(dest/'paths.csv',index=False)
    pd.concat(issues).to_csv(dest/'issues.tmp.csv',index=False)
    (dest/'issues.tmp.csv').replace(dest/'issues.csv')


def rank():
    comparisons = []
    for kind in ['weekly','issues','paths']:
        x = pd.concat(pd.read_csv(DEST/'-'.join(c)/f'{kind}.csv') for c in CASES)
        previous = pd.read_csv(OUT/f'covid-carry-{kind}.csv')
        extra = previous[previous.model.isin(['equal','four_joint','tree'])]
        a = pd.concat([x,*[extra.assign(source=k) for k in ('forward','long-changes')]],ignore_index=True)
        a.to_csv(OUT/f'covid-bridge-{kind}.csv',index=False)
        if kind=='weekly':
            continue
        if kind=='paths':
            a = a[a.area=='states']
        metrics = ['wis','logwis'] if kind=='issues' else ['peak_week_rps','peak_wis','reversal_brier','large_brier']
        for key,b in a.groupby(KEYS):
            g = b.groupby(['ref','model'])
            assert g.size().eq(2).all() and b.groupby('ref').n.nunique().eq(1).all()
            z = g[['n',*metrics]].mean().reset_index()
            if kind=='issues':
                score = z.pivot(index='ref',columns='model',values='wis')
                for size in ('none','joint','pooled'):
                    np.testing.assert_allclose(score['tree_'+size],score.tree)
            if key[2]=='observed':
                continue
            dates = pd.date_range(z.ref.min(),z.ref.max(),freq='7D').strftime('%Y-%m-%d')
            full = pd.MultiIndex.from_product([dates,z.model.unique()],names=['ref','model'])
            w = z.set_index(['ref','model']).reindex(full,fill_value=0).reset_index()
            pairs = [('half_'+k,baseline) for k in ('none','joint','pooled')
                     for baseline in ('equal','network_'+k,'tree_'+k)]
            pairs += [('half_pooled','half_'+k) for k in ('none','joint')]
            for metric in metrics:
                if z[metric].notna().all():
                    comparisons.extend(compare(w,pairs,metric,active_issues=z.ref.nunique(),**dict(zip(KEYS,key))))
    pd.DataFrame(comparisons).to_csv(OUT/'covid-bridge-comparisons.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='rank':
        rank()
    elif sys.argv[1]=='collect':
        case = CASES[int(sys.argv[2])]
        dest = DEST/'-'.join(case)
        if not (dest/'issues.csv').exists():
            collect(dest,*case)
    else:
        todo = [i for i,c in enumerate(CASES) if not (DEST/'-'.join(c)/'issues.csv').exists()]
        if len(sys.argv)>2:
            key = 'long-changes' if sys.argv[2]=='ready' else 'forward'
            todo = [i for i in todo if CASES[i][0]==key]
        print(len(CASES),'COVID interruption path comparisons,',len(todo),'remaining')
        print(','.join(map(str,todo)))

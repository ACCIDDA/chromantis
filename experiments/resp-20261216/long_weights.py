"""Choose whole 12-week COVID draws with labels released by each forecast deadline.

Two networks, both with peak losses over four and twelve weeks. One adds smaller
waves in training. The primary update gives the recent winner 75% of the paths,
keeping 50% each until four outcome weeks have been observed. Use an identical
choice for admissions, ED, all states and all forecast weeks. These exploratory
checks use 128 saved members at each rate. Both seasons motivated the comparison.
"""
from itertools import product
from pathlib import Path
import os

import numpy as np
import pandas as pd

from analog_tail import P, OUT
from chromantis.dataset.build import for_hub, load
from fall import LEVELS, loss, scores
from issue_uncertainty import compare
from trajectory import metrics

FORWARD = os.getenv('LONG_FORWARD')=='1'
STEM = 'covid-forward' if FORWARD else 'covid-long-changes'
ROOT = Path('data/experiments')/('rp16-'+STEM)/'interruptions'
RESULT = 'covid-forward-weights' if FORWARD else 'covid-long-weights'


def bank(season,rate):
    def read(arm):
        directory = ROOT/f'{season}-growth.{rate}.paths.changes.{arm}-0'
        with np.load(directory/'examples.npz') as z:
            return dict(z)
    a,b = read('none'),read('joint')
    x = np.stack([a.pop('samples'),b.pop('samples')])
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    assert x.shape==(2,len(a['dates']),128,12,2,52)
    assert tuple(a['targets'])==P.targets and a['locations'][-1]=='US'
    return a,x


def weights(panel,dates,age,x,season):
    # Use no evaluation masks or final outcomes, even to select past tasks.
    ref = dates[:,0]
    current = age[:,0,0]==0
    assert (current[:,None]==(age[:,0,:-1]==0)).all()
    channels = [list(panel['target_names']).index(t) for t in P.targets]
    issued = panel['issuance_dates'].astype('datetime64[D]')
    days = panel['dates'].astype('datetime64[D]')
    # Sensitivity to the overall level of the epidemic. Compare to the
    # typical national admission count in the model's three fitting seasons.
    # Also use the same two early seasons in both folds as a diagnostic.
    years = P.fold_labels(days)
    history = panel['targets'][:,-1,channels[0]]
    reference = {}
    end = P.training_folds.index(season)
    fit = P.training_folds[end-2:end] if FORWARD else P.training_folds
    for label,training in [('fold',fit),('early',P.training_folds[:2])]:
        use = np.isin(years,list(set(training)-{season}))
        assert not (years[use]==season).any() and np.isfinite(history[use]).all()
        reference[label] = np.median(history[use])
    q = np.quantile(x[...,:-1],LEVELS,axis=2).transpose(1,2,3,4,5,0)
    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    for i in np.flatnonzero(current):
        now = ref[i]-3
        row = np.searchsorted(issued,now)
        assert issued[row]==now
        visible = panel['asof_targets'][row,:,:-1][:,:,channels]
        assert not np.isfinite(visible[days>now-4]).any()
        released = []
        for day in ref[max(0,i-8):i]:
            # First forecast week ends three days after issue. Never count
            # a later lead until its own target Saturday has been reported.
            j = np.searchsorted(days,day)
            assert days[j]==day and day<=now-4
            t,h = np.nonzero((dates[:i]==day)&current[:i,None])
            if not len(t):
                continue
            per_target = []
            for c in range(2):
                take = np.isfinite(visible[j,:,c])
                if take.sum()<26:
                    continue
                y = visible[j,take,c]
                risk = np.array([loss(z[t,h,c][:,take].reshape(-1,len(LEVELS)),np.tile(y,len(t))).mean()
                                 for z in q])
                per_target.append(risk/max(risk.mean(),1e-10))
            if per_target:
                released.append((day,np.mean(per_target,axis=0)))
        advantage = np.mean([v[0]-v[1] for _,v in released]) if released else 0.
        vote = np.sign(advantage) if len(released)>=4 else 0.
        opts = dict(original=0.,smaller=1.,equal=.5,update=.5+.25*vote,switch=.5+.5*vote)
        trace = dict(ref=ref[i],outcomes=len(released),latest=released[-1][0] if released else None,
                     advantage=advantage,**reference)
        for n in (13,52):
            use = (days<=now-4)&(days>now-4-7*n)
            national = panel['asof_targets'][row,use,-1,channels[0]]
            assert len(national)==n and np.isfinite(national).all()
            level = np.median(national)
            trace[f'median{n}'] = level
            for label,base in reference.items():
                # Equal to the reference gives no scaled members. Half the
                # reference or below gives all members to the scaled network.
                opts[f'{label}{n}'] = np.clip(np.log2(base/level),0.,1.)
        yield i,trace,opts


def evaluate():
    panel = for_hub(load(P.panel),'covid')
    rows,trace = [],[]
    for season,rate in product(P.folds,('base','slow')):
        f,x = bank(season,rate)
        np.testing.assert_array_equal(f['locations'],panel['locations'])
        for i,a,variants in weights(panel,f['dates'],f['age'],x,season):
            info = dict(season=season,rate=rate,ref=a['ref'])
            trace.append(dict(**a,season=season,rate=rate,**variants))
            order = np.random.default_rng([818,i]).permutation(128)
            for model,weight in variants.items():
                # Use the same seed/member IDs in all variants. Replace the
                # entire trajectory for each member assigned to the second fit.
                z = x[(order<round(128*weight)).astype(int),i,np.arange(128)]
                for c,target in enumerate(P.targets):
                    take = f['mask'][i,:,c,:-1].all(0)
                    if not take.any():
                        continue
                    truth = f['truth'][i,:,c,:-1].T[take]
                    draws = z[:,:,c,:-1].transpose(2,0,1)[take]
                    path = metrics(draws,truth,c==0)
                    q = np.quantile(draws,LEVELS,axis=1).transpose(1,2,0)
                    if c==0:
                        q = np.floor(q+.5)
                    values = scores(q.reshape(-1,len(LEVELS)),truth.ravel(),c==0)
                    periods = {f'wis_{j+1}_{j+4}':values.wis.to_numpy().reshape(-1,12)[:,j:j+4].mean()
                               for j in (0,4,8)}
                    rows.append(dict(**info,model=model,target=target,n=len(truth),**periods,
                                     **values.mean().to_dict(),**path.mean().to_dict()))
    data = pd.DataFrame(rows)
    pd.DataFrame(trace).to_csv(OUT/f'{RESULT}-trace.csv',index=False)
    data.to_csv(OUT/f'{RESULT}-issues.csv',index=False)
    tests = []
    for (s,t),d in data.groupby(['season','target']):
        by = d.groupby(['ref','model'])
        assert by.size().eq(2).all() and d.groupby('ref').n.nunique().eq(1).all()
        means = by.mean(numeric_only=True)
        models = sorted(d.model.unique())
        pairs = [(k,'equal') for k in models if k!='equal']
        pairs.extend((m,k) for m in ('update','fold52') for k in ('original','smaller'))
        idx = pd.MultiIndex.from_product([pd.date_range(d.ref.min(),d.ref.max(),freq='7D'),models],
                                        names=['ref','model'])
        all_dates = means.reindex(idx,fill_value=0).reset_index()
        for metric in ('wis','logwis','wis_1_4','wis_5_8','wis_9_12','long_change_wis','drop_brier',
                       'peak_week_rps','peak_wis','large_brier','reversal_brier'):
            if means[metric].isna().all():
                continue
            for result in compare(all_dates,pairs,metric,season=s,target=t):
                result.update(issues=d.ref.nunique(),windows=result.pop('n'))
                tests.append(result)
    pd.DataFrame(tests).to_csv(OUT/f'{RESULT}-comparisons.csv',index=False)
    print(data.groupby(['season','target','model'])[['wis','wis_1_4','wis_9_12','peak_week_rps',
              'peak_wis','long_change_wis','drop_brier']].mean().round(4).to_string())


if __name__=='__main__':
    evaluate()

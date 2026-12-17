"""Update flu admission quantiles from earlier forecasts and labels available each Wednesday."""
import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from fall import LEVELS, OUT, scores
from fall_inputs import SEASON, snapshots
from issue_uncertainty import compare
from trees import PANEL, P
from widths import forecasts


def histories(s,fixed):
    ref = fixed['dates'][:,0]
    dates = ref[:,None]-7*np.arange(1,9)
    if s==SEASON:
        eps = snapshots('flu')
        for t,e in enumerate(eps):
            assert e['issuance']==str(ref[t]-3)
            np.testing.assert_array_equal(e['locations'],fixed['locations'])
            np.testing.assert_array_equal(np.asarray(e['context_dates'][-8:][::-1],dtype='datetime64[D]'),dates[t])
        y = np.stack([np.where(e['available'][-8:,0],e['values'][-8:,0],np.nan)[::-1] for e in eps])
    else:
        panel = for_hub(load(PANEL),'flusight')
        day = panel['dates'].astype('datetime64[D]')
        issue = panel['issuance_dates'].astype('datetime64[D]')
        i,j = np.searchsorted(issue,ref-3),np.searchsorted(day,dates)
        np.testing.assert_array_equal(issue[i],ref-3)
        np.testing.assert_array_equal(day[j],dates)
        np.testing.assert_array_equal(panel['locations'],fixed['locations'])
        c = list(panel['target_names']).index('nhsn_flu_admissions')
        y = panel['asof_targets'][i[:,None],j,:,c]
    np.testing.assert_array_equal(np.isfinite(y[:,0]),fixed['age'][:,0]==0)
    return y


def update(original,dates,state,history,lag,prior):
    # Each prior forecast week has at most one vote, irrespective of state count.
    # Use at most six such weeks and shrink hit frequencies toward nominal levels.
    q = original.copy()
    for t in range(len(dates)):
        for h in range(4):
            hits = []
            for k in range(lag,lag+6):
                j = t-h-1-k
                if j<0:
                    break
                assert j<t and dates[j,h]==dates[t,0]-7*(k+1)
                y = history[t,k]
                use = state & np.isfinite(y)
                if use.sum()<26:
                    continue
                x = original[:,j,h][:,use]
                hits.append(((x>y[use])+.5*(x==y[use])).mean(1))
            if not hits:
                continue
            empirical = (prior*LEVELS+np.sum(hits,axis=0))/(prior+len(hits))
            assert (np.diff(empirical)>0).all()
            # Map requested probabilities back onto the original distribution.
            q[:,t,h] = np.stack([np.interp(LEVELS,empirical,z) for z in original[:,t,h].T],axis=-1)
    return np.floor(q+.5)


def run(s):
    fixed,forecasts_by_model = forecasts('flu',s)
    state = fixed['locations']!='US'
    base = forecasts_by_model['half_gaps'][:,:,:,0]
    y = histories(s,fixed)
    choices = {'unchanged':base}
    for lag in (0,1):
        for prior in (6,18):
            key = f'{lag}-{prior}'
            q = update(base,fixed['dates'],state,y,lag,prior)
            choices[key] = q
            # A one-sided diagnostic. Hold the median and all upper quantiles fixed.
            lower = np.where((LEVELS<.5)[:,None,None,None],np.minimum(q,base[len(LEVELS)//2]),base)
            choices[key+'-lower'] = lower
    np.testing.assert_array_equal(choices['0-6'][:,0],base[:,0])
    rows,tests = [],[]
    i,h,l = np.nonzero(fixed['mask'][:,:,0])
    truth = fixed['truth'][i,h,0,l]
    data = []
    for name,q in choices.items():
        z = scores(q[:,i,h,l].T,truth,True)
        data.append(z.assign(model=name,ref=fixed['dates'][i,0],h=h,state=state[l],
                             gap=(fixed['age'][i,:,l]!=0).any(1)))
    data = pd.concat(data)
    for group,g in [('states',data[data.state]),('US',data[~data.state]),
                    ('fresh',data[data.state & ~data.gap]),('gap',data[data.state & data.gap]),
                    *[(f'h{h}',data[data.state & (data.h==h)]) for h in range(4)]]:
        if g.empty:
            continue
        by = g.groupby('model')
        rows.append(by[['wis','logwis','c50','c90','below','above','width90','bias']].mean().assign(
                    n=by.size(),group=group,season=s).reset_index())
        if group in ('states','h3'):
            by = g.groupby(['ref','model'])
            weeks = by[['wis','logwis']].mean().assign(n=by.size()).reset_index()
            for metric in ('wis','logwis'):
                pairs = [(k,'unchanged') for k in choices if k!='unchanged']
                tests.extend(compare(weeks,pairs,metric,season=s,group=group))
    return pd.concat(rows),pd.DataFrame(tests)


if __name__=='__main__':
    stats,tests = zip(*(run(s) for s in [*P.folds,SEASON]))
    tab = pd.concat(stats)
    tab.to_csv(OUT/'flu-calibration.csv',index=False)
    pd.concat(tests).to_csv(OUT/'flu-calibration-uncertainty.csv',index=False)
    print(tab.query("group=='states'").pivot(index='model',columns='season',values=['wis','logwis','c90']).round(4).to_string())

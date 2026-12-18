"""Does a missed two-week change persist into the next forecast?

Use the 128 archived sample paths for an exploratory check. For each
Wednesday, compare the latest visible two-week change with the median
change forecast three or four issues earlier. Pool across locations before
moving both late weeks of each intact path. Primary rule applies half the
mean signed error across admissions and ED. Try the opposite sign and
ignore the newest report as checks. Use no evaluation labels in updating.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from fall import LEVELS, OUT, scores
from fall_inputs import SEASON, snapshots
from issue_uncertainty import compare
from trajectory import direction, metrics

ROOT = Path('data/experiments/rp16-direct')
UNIT = np.array([5.,.0005])[:,None]


def reports(d,s,panel,f):
    ref = f['dates'][:,0]
    times = ref[:,None]-7*np.arange(4,0,-1)
    if s==SEASON:
        eps = snapshots(d)
        np.testing.assert_array_equal(np.array([e['issuance'] for e in eps],dtype='datetime64[D]'),ref-3)
        for e,t in zip(eps,times,strict=True):
            np.testing.assert_array_equal(e['locations'],f['locations'])
            np.testing.assert_array_equal(e['target_names'],f['targets'])
            np.testing.assert_array_equal(np.array(e['context_dates'][-4:],dtype='datetime64[D]'),t)
        y = np.stack([np.where(e['available'][-4:],e['values'][-4:],np.nan) for e in eps])
    else:
        days = panel['dates'].astype('datetime64[D]')
        issued = panel['issuance_dates'].astype('datetime64[D]')
        w,t = np.searchsorted(issued,ref-3),np.searchsorted(days,times)
        np.testing.assert_array_equal(issued[w],ref-3)
        np.testing.assert_array_equal(days[t],times)
        np.testing.assert_array_equal(panel['locations'],f['locations'])
        c = [list(panel['target_names']).index(k) for k in f['targets']]
        y = panel['asof_targets'][w[:,None],t][:,:,:,c].transpose(0,1,3,2)
    np.testing.assert_array_equal(np.isfinite(y[:,-1]),f['age']==0)
    np.testing.assert_array_equal(~np.isfinite(y[:,-1])&np.isfinite(y[:,-2]),f['age']==1)
    return y


def residuals(dates,age,x,y,lag):
    # For each state, compare reports two weeks apart as observed *today*
    # with the two values from a single draw made before either week ended.
    log = np.log(x+UNIT)
    predicted = np.median(log[:,:,2:]-log[:,:,:2],axis=1)
    actual = np.log(y[:,1-lag:4-lag:2]+UNIT)
    actual = actual[:,1]-actual[:,0]
    delta = np.full(age.shape,np.nan)
    for i in range(3+lag,len(dates)):
        errors = []
        for h in (0,1):
            j = i-3-h-lag
            if j<0:
                continue
            assert dates[j,h+2]==dates[i,0]-7*(lag+1) and dates[j,h]==dates[i,0]-7*(lag+3)
            err = np.where(np.isin(age[j],[0,1]),actual[i]-predicted[j,h],np.nan)
            errors.append(err[:,:-1])
        # Average the two available forecasts per state. Require a majority
        # of states before inferring a shared surprise in one target.
        a = np.stack(errors)
        for c in range(2):
            keep = np.isfinite(a[:,c]).any(0)
            if keep.sum()>=26:
                delta[i,c] = np.nanmean(a[:,c,keep],axis=0).clip(-.35,.35).mean()
    return delta[:,:,:1]


def variants(f,x,y):
    yield 'unchanged',x
    for lag in (0,1):
        z = residuals(f['dates'],f['age'],x,y,lag)
        # Give each available channel one vote.
        joint = np.nansum(z,axis=1,keepdims=True)/np.isfinite(z).sum(1,keepdims=True).clip(min=1)
        for label,r in [('shared',joint),('opposite',-joint),('own',np.nan_to_num(z))]:
            mult = np.exp(.5*np.where(np.isin(f['age'],[0,1]),r,0))
            a = x.copy()
            a[:,:,2:] *= mult[:,None,None]
            a[:,:,2:,0] = np.floor(a[:,:,2:,0]+.5)
            a[:,:,2:,1] = a[:,:,2:,1].clip(max=1.)
            np.testing.assert_array_equal(a[:,:,:2],x[:,:,:2])
            yield f'{label}_{lag}',a


def pilot(d,s,panel):
    with np.load(ROOT/f'{d}-{s}-archived-base'/'examples.npz') as bank:
        f = {k:bank[k] for k in ['dates','locations','targets','age','past','mask','truth']}
        x = bank['previous']
    assert x.shape==(len(f['dates']),128,4,2,52) and f['locations'][-1]=='US'
    y = reports(d,s,panel,f)
    rows = []
    for model,a in variants(f,x,y):
        for c,t in enumerate(f['targets']):
            info = dict(season=s,target=t,model=model)
            valid = f['mask'][:,:,c] & (f['locations']!='US')
            i,h,l = np.nonzero(valid[:,2:])
            p = np.quantile(a[i,:,h+2,c,l],LEVELS,axis=1).T
            if c==0:
                p = np.floor(p+.5)
            sc = scores(p,f['truth'][i,h+2,c,l],c==0)
            rise = np.isfinite(f['past'][:,c])
            rows.append(sc.assign(**info,ref=f['dates'][i,0],group='later'))
            rows.append(sc.assign(**info,ref=f['dates'][i,0],group='rising_later')[rise[i,l]])
            i,l = np.nonzero(valid.all(1)&rise)
            z,b = a[i,:,:,c,l],f['truth'][i,:,c,l]
            path = metrics(z,b,c==0).assign(**direction(z,b,f['past'][i,c,l],c==0))
            rows.append(path.assign(**info,ref=f['dates'][i,0],group='rising_paths'))
    return pd.concat(rows)


def main():
    summaries,changes = [],[]
    for d in ['flu','rsv','covid']:
        panel = for_hub(load('data/processed/panel-coverage'+('-rsv' if d=='rsv' else '')+'.npz'),
                        'flusight' if d=='flu' else d)
        for s in ['2024-2025','2025-2026',SEASON]:
            a = pilot(d,s,panel)
            by = a.groupby(['target','group','model'])
            summaries.append(by.mean(numeric_only=True).assign(n=by.size(),issues=by.ref.nunique(),season=s))
            for (t,g),b in a.groupby(['target','group']):
                by = b.groupby(['ref','model'])
                idx = pd.MultiIndex.from_product([pd.date_range(b.ref.min(),b.ref.max(),freq='7D'),b.model.unique()],
                                                  names=['ref','model'])
                if len(idx.levels[0])<5:
                    continue
                frame = by.mean(numeric_only=True).assign(n=by.size()).reindex(idx,fill_value=0).reset_index()
                pairs = [(m,'unchanged') for m in b.model.unique() if m!='unchanged']
                for k in (['direction_rps','peak_week_rps','change_wis','large_brier'] if g=='rising_paths' else ['wis','logwis']):
                    if b[k].notna().all():
                        changes.extend(compare(frame,pairs,k,target=t,group=g,season=s,active_issues=b.ref.nunique()))
    pd.concat(summaries).dropna(axis=1,how='all').to_csv(OUT/'growth-feedback.csv')
    pd.DataFrame(changes).to_csv(OUT/'growth-feedback-comparisons.csv',index=False)


if __name__=='__main__':
    main()

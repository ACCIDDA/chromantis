"""Audit apparent reversals after a visible rise. Revised histories enter diagnostics only."""
import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.problem import Problem
from fall import OUT
from revisions import ROOT, STUDIES, UNIT
from synchrony import decline_limits
from trajectory import direction


def histories(panel,fixed):
    days = panel['dates'].astype('datetime64[D]')
    history = fixed['dates'][:,:1]-7*np.arange(5,0,-1)
    idx = np.searchsorted(days,history)
    np.testing.assert_array_equal(days[idx],history)
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    channels = [list(panel['target_names']).index(t) for t in fixed['targets']]
    issued = panel['issuance_dates'].astype('datetime64[D]')
    w = np.searchsorted(issued,fixed['dates'][:,0]-3)
    np.testing.assert_array_equal(issued[w],fixed['dates'][:,0]-3)
    age = fixed['age']
    def rise(values):
        y = values[:,:,:,channels].transpose(0,1,3,2)
        # The archived age determines the same four weeks in both series.
        recent = np.where(age[:,None]==0,y[:,1:],y[:,:4])
        early = recent[:,:2].mean(1)
        delta = recent[:,2:].mean(1)-early
        return delta,delta>=np.maximum(.1*early,UNIT)
    change,seen = rise(panel['asof_targets'][w[:,None],idx])
    delta,stay = rise(panel['targets'][idx])
    both = np.isin(age,[0,1]) & np.isfinite(change) & np.isfinite(delta)
    np.testing.assert_array_equal(np.where(seen & np.isin(age,[0,1]),change,np.nan),fixed['past'])
    return both,delta,stay


def analyze(disease,season,rate,panel):
    study,method = STUDIES[disease]
    source = ROOT/('rp16-'+study)/'rises'/f'{season}-archived-{rate}'/'examples.npz'
    with np.load(source) as saved:
        fixed = {k:saved[k] for k in ('dates','targets','locations','mask','age','truth','past')}
        x = saved[method]
    assert x.shape[1:]==(128,4,2,52)
    both,delta,stay = histories(panel,fixed)
    for c,target in enumerate(fixed['targets']):
        complete = fixed['mask'][:,:,c].all(1) & (fixed['locations']!='US')
        eligible = np.isfinite(fixed['past'][:,c]) & complete
        comparable = both[:,c] & complete
        assert (eligible<=comparable).all()
        for i in np.flatnonzero(comparable.any(1)):
            keep = eligible[i]
            low = high = expected = observed = 0
            rps = np.nan
            if keep.any():
                actual = fixed['truth'][i,:,c].T[keep]
                draws = x[i,:,:,c][:,:,keep]
                low,high = decline_limits(draws)
                result = direction(draws.transpose(2,0,1),actual,fixed['past'][i,c,keep],c==0)
                expected = result['decline_prob'].sum()
                observed = result['decline_actual'].sum()
                rps = result['direction_rps'].mean()
                assert low<=expected<=high
            yield dict(target=target,season=season,rate=rate,method=method,members=x.shape[1],
                       issue=fixed['dates'][i,0]-3,n=keep.sum(),comparable=comparable[i].sum(),
                       revised_rises=stay[i,c,comparable[i]].sum(),
                       retained=stay[i,c,keep].sum(),opposite=(delta[i,c,keep]<0).sum(),
                       min_expected=low,max_expected=high,expected=expected,
                       observed=observed,direction_rps=rps)


def main():
    rows = []
    for disease in STUDIES:
        p = Problem.load(f'problems/us-{disease}-short-term-coverage.json')
        panel = for_hub(load(p.panel),'flusight' if disease=='flu' else disease)
        for s in p.folds:
            for rate in ('base','slow'):
                rows.extend(analyze(disease,s,rate,panel))
    d = pd.DataFrame(rows)
    keys = ['target','season','issue']
    by = d.groupby(keys)
    assert by.rate.nunique().eq(2).all()
    assert by[['n','comparable','revised_rises','retained','opposite','observed']].nunique().eq(1).all().all()
    d.to_csv(OUT/'visible-rises-issues.csv',index=False)
    # Average the scores, not a mixture of draws. Each forecast issue counts once.
    pooled = by.mean(numeric_only=True)
    pooled['direction_rps'] *= pooled.n
    g = pooled.groupby(['target','season'])
    summary = g.sum().drop(columns='members').assign(issues=g.direction_rps.count())
    summary.direction_rps /= summary.n
    summary.to_csv(OUT/'visible-rises.csv')
    print(summary.round(3).to_string())


if __name__=='__main__':
    main()

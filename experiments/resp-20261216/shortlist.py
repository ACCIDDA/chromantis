"""Compare fixed weekly recipes, sampled forecasts and trees on the same two held-out seasons.

Use pilot neural fits only for a dry run. Confirmation takes the new eight-seed
fits of each specified network. Compare the rates separately and keep every
native alternative for inspection, without choosing on a single test season.
"""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blend_paths import margins
from coupling import tree_quantiles
from fall import OUT
from issue_uncertainty import compare
from refit import flu_blends, respiratory_blends, weekly
from rsv_mix import mixtures
from seasons import PAIRS, PROBLEM
from strict import archived_rises, reference

ROOT = Path('data/experiments')
PILOT = dict(flu='rp16-flu-delays',rsv='rp16-rsv-context',covid='rp16-covid-turns')
FRESH = dict(flu='rp16-flu-gap-confirm',rsv='rp16-rsv-delays',covid='rp16-covid-movement')
BLEND = dict(flu='gap_blend',rsv='rsv_split',covid='scaled_quarter')


def candidates(disease,s,v,study):
    with np.load(reference(disease,s,v)) as f:
        fixed = dict(f)
    fixed['past'] = archived_rises(disease,s,fixed)
    models = {m:fixed[m] for m in PAIRS[disease]}
    a,b = PAIRS[disease][:2]
    half = (fixed[a]+fixed[b])/2
    half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
    fixed['half'] = models['half'] = half

    def network(key):
        with np.load(ROOT/study/'paired'/key/f'{disease}-{s}-{v}.npz') as z:
            for k in ('dates','targets','locations'):
                np.testing.assert_array_equal(z[k],fixed[k])
            models['mixture.'+key] = z['q']
            return models['mixture.'+key]

    if disease=='flu':
        forecasts = margins(fixed,tree_quantiles(s,v))
        for rate in ('base','slow'):
            networks = {'base.weekly.'+k:network(rate+'.weekly.'+k) for k in ('both','ed')}
            flu_blends(fixed,forecasts,networks,s,v)
            if rate=='base':
                models.update({k:forecasts[k] for k in ('half_gaps','tree','ed_trees','gap_blend','wider_rises')})
            else:
                models['gap_blend_slow'] = forecasts['gap_blend']
    else:
        forecasts = {}
        respiratory_blends(disease,v,fixed,forecasts,s)
        models.update(forecasts)
        if disease=='rsv':
            for rate in ('base','slow'):
                key = '.half.original' if study==FRESH[disease] else '.code0.changes.half'
                blends = mixtures(fixed,network(rate+key),models['tree'])
                if rate=='base':
                    for k in ('previous','previous_fallback','neural','split','short_gap','equal','quarter'):
                        models['rsv_'+k] = blends[k]
                else:
                    models['rsv_split_slow'] = blends['split']
    return fixed,models


def evaluate(disease,fresh):
    study = (FRESH if fresh else PILOT)[disease]
    rows,issues = [],[]
    for season,view in product(PROBLEM.folds,('archived','reported')):
        fixed,models = candidates(disease,season,view,study)
        # In one flu issue only Louisiana and Mississippi have late admissions.
        current = (fixed['age'][:,0,fixed['locations']!='US']==0).all(1)
        complete = pd.Series(current,index=fixed['dates'][:,0].astype(str))
        for name,q in models.items():
            r,w = weekly(q,fixed,dict(model=name,season=season,inputs=view))
            rows.extend(r)
            for frame in w:
                frame['ref'] = frame.ref.astype(str)
                frame['current'] = frame.ref.map(complete)
                assert frame.ref.isin(complete.index).all()
                issues.append(frame)
    scores = pd.DataFrame(rows)
    weeks = pd.concat(issues,ignore_index=True)
    if fresh:
        # Empirical 4,096-draw distributions. The mixture rows above use
        # interpolation of 23 quantiles from each seed instead.
        def native(label):
            d = pd.read_csv(OUT/f'{study}-draws-{label}.csv')
            return d.assign(model='draws.'+d.model)
        draws = native('issues')
        keys = ['season','inputs','target','ref','n']
        check = weeks[weeks.model=='half'][keys+['current']]
        draws = draws.merge(check,on=keys,how='left',validate='m:1')
        assert draws.current.notna().all() and draws.groupby('model').size().eq(len(check)).all()
        weeks = pd.concat([weeks,draws],ignore_index=True)
        scores = pd.concat([scores,native('weekly')],ignore_index=True)
    names = set(weeks.model)
    assert scores.groupby(['season','inputs','target','group']).n.nunique().eq(1).all()
    by = scores[scores.group=='states'].set_index(['season','inputs','target','model']).sort_index()
    assert by.index.is_unique
    tests = []
    focus = BLEND[disease]
    tree = 'scaled_trees' if disease=='covid' else 'tree'
    pairs = [(m,k) for m in (focus,tree) for k in sorted(names) if m!=k]
    for (s,v,t),g in weeks.groupby(['season','inputs','target']):
        assert g.groupby('ref').model.nunique().eq(len(names)).all()
        for metric in ('wis','logwis'):
            if metric=='logwis' and t.startswith('nssp'):
                continue
            actual = (g[metric]*g.n).groupby(g.model).sum()/g.n.groupby(g.model).sum()
            np.testing.assert_allclose(actual,by.loc[(s,v,t),metric].reindex(actual.index))
            for group,n in [('all',g.n),('all_states_current',g.n.where(g.current,0))]:
                info = dict(season=s,inputs=v,target=t,period=group)
                for row in compare(g.assign(n=n),pairs,metric,**info):
                    tests.append(dict(row,issues=g.ref[n>0].nunique()))
    tag = 'confirmation' if fresh else 'pilot'
    scores.to_csv(OUT/f'{disease}-shortlist-{tag}.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{disease}-shortlist-{tag}-comparisons.csv',index=False)
    print(by.reset_index().query("inputs=='archived'").pivot(index=['target','model'],columns='season',
          values='wis').round(5).to_string(),flush=True)


if __name__=='__main__':
    assert sys.argv[1] in ('pilot','confirmation')
    for disease in sys.argv[2:] or PAIRS:
        evaluate(disease,sys.argv[1]=='confirmation')

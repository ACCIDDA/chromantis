"""Assemble the archived forecast comparison from the same forecasts used for the trajectory export.

Include the earlier fixed model, December challenger and equal quantile
blend. Retain separate rows for each training and evaluation window. Check
state task counts and issue-weighted scores against the previous summaries.
"""
import numpy as np
import pandas as pd

from export_paths import MODELS
from fall import OUT
from fall_inputs import SEASON
from fall_tasks import benchmark, views
from issue_uncertainty import compare
from refit import weekly
from seasons import PAIRS, PROBLEM
from strict import reference

KEY = ['disease','season','inputs','target']
TEST = ['network','common_blend','disease_blend']
PATH_METRICS = ['peak_week_rps','peak_wis','peak_logwis','reversal_brier','large_brier','direction_rps',
                'continue_prob','continue_actual','decline_prob','decline_actual','change_wis']


def direct(kind):
    d = pd.read_csv(OUT/f'direct-{kind}.csv')
    return d[(d.rate=='base')&d.model.isin(MODELS)].drop(columns='rate').replace({'model':MODELS})


def reference_rows():
    for disease,(parent,new,*extra) in PAIRS.items():
        earlier = pd.read_csv(OUT/f'{disease}-shortlist-confirmation.csv')
        fall = pd.read_csv(OUT/f'rp16-{disease}-refit-weekly.csv').assign(season=SEASON)
        for s in [*PROBLEM.folds,SEASON]:
            for v in (views(disease) if s==SEASON else ['archived','reported']):
                path = benchmark(disease,v) if s==SEASON else reference(disease,s,v)
                with np.load(path) as z:
                    f = dict(z)
                keys = {parent:'parent',new:'challenger','half':'equal_blend',**{k:k for k in extra}}
                if s==SEASON:
                    keys['submitted'] = 'submitted'
                else:
                    q = (f[parent]+f[new])/2
                    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
                    f['half'] = q
                a = fall if s==SEASON else earlier
                a = a[(a.season==s)&(a.inputs==v)&a.model.isin(keys)].copy()
                assert set(a.model)==set(keys)
                frames = []
                for model,label in keys.items():
                    _,issues = weekly(f[model],f,dict(disease=disease,season=s,inputs=v,model=label))
                    frames.extend(issues)
                yield a.assign(disease=disease).replace({'model':keys}),pd.concat(frames)


def paired(data,metrics):
    for key,d in data.groupby(KEY):
        pairs = [(k,m) for k in TEST for m in d.model.unique() if k!=m]
        dates = pd.date_range(d.ref.min(),d.ref.max(),freq='7D')
        full = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
        for metric in metrics:
            n = 'n_rising' if metric in ('direction_rps','change_wis') else 'n'
            if d[metric].isna().all():
                continue
            assert d.groupby('ref')[n].nunique().eq(1).all()
            a = d.set_index(['ref','model'])[[metric,n]].rename(columns={n:'n'})
            assert a.loc[a.n>0,metric].notna().all() and a.index.is_unique
            a = a.reindex(full).fillna(0).reset_index()
            active = a[a.n>0].ref.nunique()
            if active<5:
                continue
            for row in compare(a,pairs,metric,**dict(zip(KEY,key))):
                yield dict(row,issues=active)


def path_summary(p):
    keys = KEY+['area','model']
    by = p.groupby(keys)
    result = by[['n','n_rising']].sum()
    for metric in PATH_METRICS:
        is_rise = metric in PATH_METRICS[5:]
        count = 'n_rising' if is_rise else 'n'
        if is_rise:
            assert p.loc[p.n_rising>0,metric].notna().all()
        numerator = (p[metric]*p[count]).groupby([p[k] for k in keys]).sum(min_count=1)
        result[metric] = numerator/result[count]
    return result.reset_index()


def main():
    summary,issues = zip(*reference_rows())
    results = pd.concat([direct('weekly'),*summary],ignore_index=True)
    weeks = pd.concat([direct('issues'),*issues],ignore_index=True)
    paths = direct('paths')
    for frame in (weeks,paths):
        frame['ref'] = pd.to_datetime(frame.ref)
    assert results.groupby(KEY+['group']).n.nunique().eq(1).all()
    assert weeks.groupby(KEY+['ref']).n.nunique().eq(1).all()
    keys = KEY+['model']
    expected = results[results.group=='states'].set_index(keys).sort_index()
    actual = weeks.groupby(keys)
    assert expected.index.equals(actual.size().index)
    np.testing.assert_array_equal(expected.n,actual.n.sum())
    for metric in ['wis','logwis']:
        sums = (weeks[metric]*weeks.n).groupby([weeks[k] for k in keys]).sum(min_count=1)
        np.testing.assert_allclose(expected[metric],sums/expected.n,rtol=1e-7)
    # Keep two fully held-out seasons separate from the selected fall.
    states = results[results.group=='states'].copy()
    assert states.groupby(KEY).model.nunique().eq(states.groupby(KEY).size()).all()
    for metric in ('wis','logwis'):
        tree = states[states.model=='tree'].set_index(KEY)[metric]
        states[metric+'_vs_tree_pct'] = 100*(states[metric]/states.set_index(KEY).index.map(tree).to_numpy()-1)
    states.sort_values(KEY+['wis']).to_csv(OUT/'decision-overall.csv',index=False)
    for d,g in results.groupby('disease'):
        g.sort_values(KEY+['group','model']).to_csv(OUT/f'decision-{d}-weekly.csv',index=False)
    path_summary(paths).to_csv(OUT/'decision-paths.csv',index=False)
    a = pd.DataFrame(paired(weeks,['wis','logwis']))
    b = pd.DataFrame(paired(paths[paths.area=='states'],PATH_METRICS[:6]+['change_wis']))
    pd.concat([a,b]).to_csv(OUT/'decision-paired.csv',index=False)


if __name__=='__main__':
    main()

"""Balance the other training choices when comparing one change in the December searches."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.model.scenario import Scenario
from issue_uncertainty import compare, OUT

ROOT = Path('data/experiments')
KEYS = ['season','inputs','target']
SEEDS = list(map(str,range(416,424)))


def design(study):
    """Identify exact parameter pairs from the plans, independently of score rank."""
    cases = {}
    for name in (['joint','cross'] if study=='cross' else [study]):
        spec = json.loads(Path(__file__).with_name(f'rp16-{name}.json').read_text())
        assert list(map(str,spec['seeds']))==SEEDS
        for label,text in spec['candidates'].items():
            s = Scenario.from_string(text)
            if study=='cross' and (s.far_share or s.season_bag):
                continue
            cases[label] = (s,ROOT/f'rp16-{name}'/'paired'/label)
    inverse = {s.scenario_string:k for k,(s,_) in cases.items()}
    assert len(cases)==len(inverse)==(32 if study=='joint' else 16)
    contrasts = {}
    def effect(label,control,change,**where):
        pairs = []
        for k,(s,_) in cases.items():
            if all(getattr(s,a)==b for a,b in (control|where).items()):
                altered = replace(s,**change)
                pairs.append((inverse[altered.scenario_string],k))
        assert pairs and len(pairs)==len(cases)//(2**(1+len(where)))
        contrasts[label] = pairs
    if study!='cross':
        for suffix,fixed in [('',{}),('_growth',dict(decoder='growth')),('_quantile',dict(decoder='quantile'))]:
            if suffix and study=='flu':
                continue
            effect('random_seasons'+suffix,dict(season_bag=0.),dict(season_bag=.75),**fixed)
            effect('late_weight'+suffix,dict(far_share=0.),dict(far_share=.7),**fixed)
    if study=='flu':
        effect('calendar_shift',dict(calendar_jitter=0,fixed_holidays=False),
               dict(calendar_jitter=35,fixed_holidays=True))
    else:
        effect('sampled_growth',dict(decoder='quantile',turn_width=0.),dict(decoder='growth',turn_width=1.))
    if study=='cross':
        for tag,cond in [('',{}),('_no_summary',dict(season_code=0)),('_with_summary',dict(season_code=4))]:
            effect('neighbors'+tag,dict(spatial='national_broadcast'),dict(spatial='neighbors'),**cond)
        for tag,cond in [('',{}),('_national',dict(spatial='national_broadcast')),('_neighbors',dict(spatial='neighbors'))]:
            effect('season_summary'+tag,dict(season_code=0),dict(season_code=4),**cond)
    return cases,contrasts


def statistics(data,contrasts):
    # Average losses across matched choices. Within one choice, mixture is the
    # score of the equal-weight predictive distribution over eight fits.
    groups = KEYS+['group']
    assert data.groupby(groups).n.nunique().eq(1).all()
    assert not data.duplicated(groups+['name','kind']).any()
    results = []
    for metric in ['wis','logwis']:
        d = data[data.target.str.startswith('nhsn_')] if metric=='logwis' else data
        values = d.pivot(index=groups+['n'],columns=['name','kind'],values=metric)
        for factor,pairs in contrasts.items():
            def matched(side):
                cols = [(p[side],k) for p in pairs for k in ['mixture',*SEEDS]]
                return values.loc[:,cols].to_numpy().reshape(len(values),len(pairs),9)
            a,b = matched(0),matched(1)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            delta = a-b
            seeds = delta[:,:,1:].mean(1)
            score,base = a[:,:,0].mean(1),b[:,:,0].mean(1)
            results.append(values.index.to_frame(index=False).assign(
                metric=metric,factor=factor,score=score,baseline=base,
                change_pct=100*np.divide(score-base,base,out=np.full_like(base,np.nan),where=base>0),
                settings=len(pairs),settings_better=(delta[:,:,0]<0).sum(1),
                seeds_better=(seeds<0).sum(1),seed_delta=seeds.mean(1),seed_delta_sd=seeds.std(1,ddof=1)))
    return pd.concat(results,ignore_index=True)


def uncertainty(data,contrasts):
    calendar = pd.read_csv(OUT/'hub-weeks.csv').set_index(['disease','ref']).hub_file
    rows = []
    for (season,view,target),g in data.groupby(KEYS):
        counts = g.pivot(index='ref',columns='name',values='n')
        assert counts.notna().all().all() and counts.nunique(axis=1).eq(1).all()
        issued = calendar.loc[target.split('_')[1]].loc[counts.index]
        for metric in ['wis','logwis']:
            if metric=='logwis' and target.startswith('nssp_'):
                continue
            means = g.pivot(index='ref',columns='name',values=metric+'_sum')/counts
            assert np.isfinite(means.to_numpy()).all()
            sides = {}
            for factor,pairs in contrasts.items():
                for i,suffix in enumerate(['','_base']):
                    sides[factor+suffix] = means[[p[i] for p in pairs]].mean(axis=1)
            weekly = pd.DataFrame(sides).reset_index().melt(id_vars='ref',var_name='model',value_name=metric)
            pairs = [(f,f+'_base') for f in contrasts]
            assert issued.notna().all() and issued.sum()>4
            for period,keep in [('all',issued.notna()),('hub_dates',issued)]:
                # Keep the complete calendar with zero task weight on excluded dates.
                weekly['n'] = weekly.ref.map(counts.iloc[:,0].where(keep,0))
                for row in compare(weekly,pairs,metric,season=season,inputs=view,target=target,period=period):
                    row['issues'] = int(keep.sum())
                    rows.append(row)
    return pd.DataFrame(rows).rename(columns={'model':'factor'}).drop(columns='baseline')


def analyze(study):
    cases,contrasts = design(study)
    if study=='cross':
        manifests = [json.loads((ROOT/f'rp16-{key}'/'experiment.json').read_text()) for key in ['joint','cross']]
        for key in ('dataset_sha256','problem_sha256','population_sha256','eval_members'):
            assert manifests[0][key]==manifests[1][key]
        for file in ('model/network.py','experiment/training.py','experiment/fit.py'):
            sources = [(ROOT/f'rp16-{key}'/'code/src/chromantis'/file).read_bytes() for key in ['joint','cross']]
            assert sources[0]==sources[1]
    scores,issues = [],[]
    for name,(_,folder) in cases.items():
        s = pd.read_csv(folder/'scores.csv',dtype={'kind':str})
        d = pd.read_csv(folder/'issues.csv').query("kind=='mixture'")
        assert s.name.eq(name).all() and d.name.eq(name).all()
        scores.append(s[s.kind.isin(['mixture',*SEEDS])])
        issues.append(d)
    effects = statistics(pd.concat(scores),contrasts)
    intervals = uncertainty(pd.concat(issues),contrasts)
    keys = KEYS+['factor','metric','n']
    full = intervals.query("period=='all'").set_index(keys)
    state = effects.query("group=='states'").set_index(keys)
    assert len(full)==len(state)
    np.testing.assert_allclose(state[['score','baseline']],full.loc[state.index,['score','reference_score']],rtol=1e-8)
    effects.to_csv(OUT/f'rp16-{study}-effects.csv',index=False)
    intervals.to_csv(OUT/f'rp16-{study}-effects-issues.csv',index=False)
    return effects


if __name__=='__main__':
    print(analyze(sys.argv[1]).query("inputs=='archived' and metric=='wis' and group=='states'").pivot(
          index='factor',columns=['target','season'],values='change_pct').round(3).to_string())

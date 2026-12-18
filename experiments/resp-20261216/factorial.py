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
RSV_SEEDS = {'rsv-context':list(map(str,range(512,520))), 'rsv-delays':list(map(str,range(552,560))),
             'rsv-levels':list(map(str,range(640,648)))}


def design(study):
    """Identify exact parameter pairs from the plans, independently of score rank."""
    cases = {}
    for name in (['joint','cross'] if study=='cross' else [study]):
        spec = json.loads(Path(__file__).with_name(f'rp16-{name}.json').read_text())
        assert list(map(str,spec['seeds']))==RSV_SEEDS.get(study,SEEDS)
        for label,text in spec['candidates'].items():
            s = Scenario.from_string(text)
            if study=='cross' and (s.far_share or s.season_bag):
                continue
            cases[label] = (s,ROOT/f'rp16-{name}'/'paired'/label)
    inverse = {s.scenario_string:k for k,(s,_) in cases.items()}
    assert len(cases)==len(inverse)=={'joint':32,'rsv-context':36,'rsv-delays':20,'rsv-levels':24}.get(study,16)
    contrasts = {}
    if study=='rsv-levels':
        for arm,ref in [('joint','original'),('counts','original'),('ed','original'),
                        ('time','original'),('combined','time'),('combined','joint'),('combined','original')]:
            contrasts[f'{arm}_vs_{ref}'] = [
                (f'{r}.{s}.{arm}',f'{r}.{s}.{ref}') for r in ('base','slow') for s in ('near','half')]
        return cases,contrasts
    if study=='rsv-delays':
        for label,control,change,n in [
                ('uniform_gaps',dict(season_code=0,long_outages=True),
                 dict(uniform_outages=True,long_outages=False),8),
                ('ed_delay',dict(season_code=0,ed_delay=0.),dict(ed_delay=.5),8),
                ('remove_summary',dict(season_code=4),dict(season_code=0),4),
                ('equal_context',dict(spatial='neighbors'),dict(spatial='neighbors_us'),10)]:
            pairs = [(inverse[replace(s,**change).scenario_string],k) for k,(s,_) in cases.items()
                     if all(getattr(s,a)==v for a,v in control.items())]
            assert len(pairs)==n
            contrasts[label] = pairs
        return cases,contrasts
    def effect(label,control,change,**where):
        pairs = []
        for k,(s,_) in cases.items():
            if study=='rsv-context' and not s.release_dropout:
                continue
            if all(getattr(s,a)==b for a,b in (control|where).items()):
                altered = replace(s,**change)
                pairs.append((inverse[altered.scenario_string],k))
        levels = 4 if study=='rsv-context' and 'spatial' in control else 2
        count = 32 if study=='rsv-context' else len(cases)
        assert pairs and len(pairs)==count//(levels*2**len(where))
        contrasts[label] = pairs
    if study=='rsv-context':
        for a,b in [('adaptive_neighbors_us','neighbors_us'),('adaptive_neighbors_us','neighbors'),
                    ('adaptive_neighbors_us','national_broadcast'),('neighbors_us','neighbors'),
                    ('neighbors_us','national_broadcast'),('national_broadcast','neighbors')]:
            effect(a+'_vs_'+b,dict(spatial=b),dict(spatial=a))
        effect('season_summary',dict(season_code=0),dict(season_code=4))
        effect('weekly_changes',dict(weekly_noise=False),dict(weekly_noise=True,change_weight=2.))
        unmasked = [(k,s) for k,(s,_) in cases.items() if not s.release_dropout]
        assert len(unmasked)==4 and all(s.spatial=='neighbors' and s.season_code==4 for _,s in unmasked)
        contrasts['training_gaps'] = [(inverse[replace(s,release_dropout=.25,long_outages=True).scenario_string],k)
                                      for k,s in unmasked]
        return cases,contrasts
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


def statistics(data,contrasts,seed_ids=SEEDS):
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
                cols = [(p[side],k) for p in pairs for k in ['mixture',*seed_ids]]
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


def uncertainty(data,contrasts,*,rsv_context=False):
    calendar = pd.read_csv(OUT/'hub-weeks.csv').set_index(['disease','ref']).hub_file
    rows = []
    for (season,view,target),g in data.groupby(KEYS):
        counts = g.pivot(index='ref',columns='name',values='n')
        assert counts.notna().all().all() and counts.nunique(axis=1).eq(1).all()
        issued = calendar.loc[target.split('_')[1]].loc[counts.index]
        assert issued.notna().all()
        periods = dict(all=issued.notna())
        # The pinned RSV Hub has no ensemble files in 2024–25. There is no
        # Hub-date subset for that season, but the archived reports are usable.
        if issued.any():
            assert issued.sum()>4
            periods['hub_dates'] = issued
        else:
            assert target.split('_')[1]=='rsv' and season=='2024-2025'
        if rsv_context:
            from outage_switch import ages
            age = ages('rsv',season).set_index('ref').loc[counts.index,'age']
            periods['current_admissions'] = age==0
            if season=='2025-2026':
                assert (age>0).sum()==7
                periods['delayed_admissions'] = age>0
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
            for period,keep in periods.items():
                # Keep the complete calendar with zero task weight on excluded dates.
                weekly['n'] = weekly.ref.map(counts.iloc[:,0].where(keep,0))
                # The seven consecutive delays are one event. Report deletion
                # sensitivity without a season bootstrap over zero-weight dates.
                subset = weekly[weekly.n>0] if period=='delayed_admissions' else weekly
                for row in compare(subset,pairs,metric,season=season,inputs=view,target=target,period=period):
                    row['issues'] = int(keep.sum())
                    rows.append(row)
    return pd.DataFrame(rows).rename(columns={'model':'factor'}).drop(columns='baseline')


def rsv_paths(data,panel,study='rsv-context'):
    """Score four-week paths on the same state trends as the weekly RSV comparisons."""
    from paired import rsv_trends, FIXED
    cases,contrasts = design(study)
    metrics = ['peak_week_rps','peak_wis','peak_logwis','total_wis','total_logwis',
               'reversal_brier','large_brier','interior_brier','later_brier']
    rows = []
    for (season,view,target),g in data[data.kind=='intact'].groupby(KEYS):
        with np.load(FIXED/'rv-s-r01'/'archived'/f'rsv-{season}.npz') as f:
            c = list(f['targets']).index(target)
            i,l = np.nonzero(f['mask'][:,:,c].all(1)&(f['locations']!='US'))
            tags = pd.DataFrame(dict(ref=f['dates'][i,0].astype(str),location=f['locations'][l],
                **{k:v[i,l] for k,v in rsv_trends(panel,f).items()}))
        assert set(g.name)==set(cases) and len(g)==len(tags)*len(cases)
        g = g.merge(tags,on=['ref','location'],validate='m:1',how='left')
        assert g.current_admissions.notna().all() and not g.duplicated(['name','ref','location']).any()
        dates = sorted(tags.ref.unique())
        groups = ['current_admissions','opposite_trend','same_trend']
        if study=='rsv-levels':
            groups.append('current_rising')
            g['current_rising'] = g.current_admissions & g.direction_rps.notna()
            assert g.groupby(['ref','location']).current_rising.nunique().eq(1).all()
            tags = g.drop_duplicates(['ref','location'])
        if study in ('rsv-delays','rsv-levels') and season=='2025-2026':
            groups.append('delayed_admissions')
            g['delayed_admissions'] = ~g.current_admissions
            tags = tags.assign(delayed_admissions=~tags.current_admissions)
        for group in groups:
            by = g[g[group]].groupby(['ref','name'])
            n = tags[tags[group]].groupby('ref').size().reindex(dates,fill_value=0)
            measures = ['direction_rps','change_wis'] if group=='current_rising' else metrics
            stat = by[measures].mean()
            for metric in measures:
                if stat[metric].isna().all():
                    continue
                values = stat[metric].unstack('name').reindex(dates,fill_value=0)
                assert np.isfinite(values.to_numpy()).all()
                sides = {}
                for factor,pairs in contrasts.items():
                    for j,suffix in enumerate(['','_base']):
                        sides[factor+suffix] = values[[p[j] for p in pairs]].mean(axis=1)
                d = pd.DataFrame(sides).reset_index().melt(id_vars='ref',var_name='model',value_name=metric)
                # Keep skipped dates at zero weight to preserve actual four-week blocks.
                d['n'] = d.ref.map(n)
                if group=='delayed_admissions':
                    d = d[d.n>0]
                    assert d.ref.nunique()==7
                for row in compare(d,[(k,k+'_base') for k in contrasts],metric,
                                   season=season,inputs=view,target=target,group=group):
                    row['issues'] = int((n>0).sum())
                    rows.append(row)
    return pd.DataFrame(rows).rename(columns={'model':'factor'}).drop(columns='baseline')


def analyze(study):
    cases,contrasts = design(study)
    seed_ids = RSV_SEEDS.get(study,SEEDS)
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
        scores.append(s[s.kind.isin(['mixture',*seed_ids])])
        issues.append(d)
    effects = statistics(pd.concat(scores),contrasts,seed_ids)
    intervals = uncertainty(pd.concat(issues),contrasts,rsv_context=study in RSV_SEEDS)
    keys = KEYS+['factor','metric','n']
    full = intervals.query("period=='all'").set_index(keys)
    state = effects.query("group=='states'").set_index(keys)
    assert len(full)==len(state)
    np.testing.assert_allclose(state[['score','baseline']],full.loc[state.index,['score','reference_score']],rtol=1e-8)
    if study in RSV_SEEDS:
        now = intervals.query("period=='current_admissions'").set_index(keys)
        check = effects.query("group=='current_admissions'").set_index(keys)
        assert len(now)==len(check)
        np.testing.assert_allclose(check[['score','baseline']],now.loc[check.index,['score','reference_score']],rtol=1e-8)
    effects.to_csv(OUT/f'rp16-{study}-effects.csv',index=False)
    intervals.to_csv(OUT/f'rp16-{study}-effects-issues.csv',index=False)
    return effects


if __name__=='__main__':
    print(analyze(sys.argv[1]).query("inputs=='archived' and metric=='wis' and group=='states'").pivot(
          index='factor',columns=['target','season'],values='change_pct').round(3).to_string())

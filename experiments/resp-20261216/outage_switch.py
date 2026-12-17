"""Use a second ensemble only during nationwide reporting gaps. Switch the entire issue together."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from issue_uncertainty import OUT, compare

ROOT = Path('data/experiments')
STUDIES = ('rp16-covid-outages','rp16-rsv-paths','rp16-covid-turns')
KEYS = ['season','inputs','target']


def routing(study,names):
    # Every pair is matched on architecture, learning rate, and eight training seeds.
    # Use only a single observable trigger, shared by all states, horizons and outcomes.
    pairs = []
    for name in names:
        prefix,setting = name.rsplit('.',1)
        if study=='rp16-covid-outages':
            if setting!='unchanged':
                pairs.append((name,prefix+'.unchanged'))
        elif study=='rp16-covid-turns' and prefix.endswith('.gaps'):
            pairs.append((name,name.replace('.gaps.','.paths.')))
        elif study=='rp16-rsv-paths':
            if setting in ('gaps','gaps_changes'):
                pairs.append((name,prefix+('.usual' if setting=='gaps' else '.changes')))
    assert pairs and all(base in names for _,base in pairs)
    return pairs


def ages(disease,season):
    folder = ROOT/'rp16-strict'
    if disease=='rsv':
        folder = folder/'rv-s-r01'
    with np.load(folder/'archived'/f'{disease}-{season}.npz') as f:
        a = f['age'][:,:,f['locations']!='US']
        assert (a[:,0]==a[:,0,:1]).all()
        return pd.DataFrame(dict(ref=f['dates'][:,0].astype(str),age=a[:,0,0],ed_fresh=(a[:,1]==0).sum(1)))


def read_scores(root,name,paths):
    if paths:
        d = pd.read_csv(root/'trajectories'/f'{name}.csv.gz')
        by = d[d.kind=='intact'].groupby(KEYS+['ref'])
        return by.mean(numeric_only=True).assign(n=by.size(),model=name).reset_index()
    d = pd.read_csv(root/'paired'/name/'issues.csv')
    d = d[d.kind=='mixture'].copy()
    assert d.name.eq(name).all()
    return d.assign(model=name,wis=d.wis_sum/d.n,logwis=d.logwis_sum/d.n)[KEYS+['ref','model','n','wis','logwis']]


def summarize(study,paths=False):
    root = ROOT/study
    spec = json.loads((Path(__file__).parent/f'{study}.json').read_text())
    names = [k for k in spec['candidates'] if not (paths and k.startswith('quantile.'))]
    pairs = routing(study,names)
    disease = study.split('-')[1]
    scores = pd.concat([read_scores(root,k,paths) for k in names])
    rows,uncertainty = [],[]
    for (season,view,target),data in scores.groupby(KEYS):
        meta = dict(season=season,inputs=view,target=target)
        data = data.merge(ages(disease,season),on='ref',how='left',validate='m:1')
        assert data.age.notna().all() and not data.duplicated(['ref','model']).any()
        assert data.groupby('ref').size().eq(len(names)).all() and data.groupby('ref').n.nunique().eq(1).all()
        # Use the same before-fill availability flag on both replays.
        switched = []
        contrasts = []
        for fallback,normal in pairs:
            trigger = data.age!=0
            chosen = data[(trigger & (data.model==fallback))|(~trigger & (data.model==normal))]
            assert chosen.ref.is_unique and len(chosen)==data.ref.nunique()
            key = 'switch.'+fallback
            switched.append(chosen.assign(model=key))
            contrasts.extend([(fallback,normal),(key,normal),(key,fallback)])
        d = pd.concat([data,*switched],ignore_index=True)
        if study=='rp16-covid-turns':
            contrasts.extend((name,name.replace('.changes','.usual')) for name in names
                             if name.endswith('.changes') and '.ed.' not in name)
        groups = dict(all=d.age.notna(),absent=d.age<0,stale=d.age>0,current=d.age==0,
                      both_current=(d.age==0)&(d.ed_fresh>=26),ed_delayed=(d.age==0)&(d.ed_fresh<26))
        metrics = (['peak_week_rps','reversal_brier','large_brier','interior_brier','peak_wis','total_wis','later_brier']
                   if paths else ['wis','logwis'])
        for metric in metrics:
            if d[metric].isna().all():
                continue
            assert np.isfinite(d[metric]).all()
            uncertainty.extend(compare(d,contrasts,metric,group='all',**meta))
            if study=='rp16-covid-turns':
                # Zero-weight skipped weeks to keep four-week blocks on the real calendar.
                current = d.assign(n=d.n.where(d.age==0,0))
                for row in compare(current,contrasts,metric,group='current',**meta):
                    row['issues'] = d.loc[d.age==0,'ref'].nunique()
                    uncertainty.append(row)
            for group,take in groups.items():
                if not take.any():
                    continue
                by = d[take].assign(total=lambda x:x.n*x[metric]).groupby('model')
                stat = by[['n','total']].sum()
                rows.append((stat.total/stat.n).rename('score').to_frame().assign(n=stat.n,issues=by.size(),
                            metric=metric,group=group,**meta).reset_index())
    result = pd.concat(rows,ignore_index=True)
    prefix = study+('-switch-paths' if paths else '-switch-weekly')
    result.to_csv(OUT/f'{prefix}.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/f'{prefix}-uncertainty.csv',index=False)
    return result


if __name__=='__main__':
    assert sys.argv[1] in STUDIES
    result = summarize(sys.argv[1],'paths' in sys.argv[2:])
    print(result.query("group=='all' and inputs=='archived' and metric in ['wis','peak_week_rps']").pivot(
        index='model',columns=['target','season'],values='score').round(5).to_string())

"""Sensitivity of existing scores to the mix of issues. No forecast values from other teams."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

OUT = Path('output/resp-20261216')
ROOT = Path('data/experiments')
# Pin the Dec 16 archive trees. Use only the existence of dated ensemble files.
ARCHIVES = {
    'flu':('FluSight-forecast-hub','FluSight-ensemble','e7ec8f89232af74f01125d6ad281106aca3bf402'),
    'covid':('covid19-forecast-hub-fork','CovidHub-ensemble','68f5ca1341102dac30c557af1115a0e34a09a40f'),
    'rsv':('rsv-forecast-hub-fork','RSVHub-ensemble','83cbdb7fcbd6241f810606e85015a93d3700ce81'),
}
GAP = pd.date_range('2025-10-04','2025-11-15',freq='7D').strftime('%Y-%m-%d')


def calendar():
    rows = []
    for disease,(repo,model,commit) in ARCHIVES.items():
        raw = subprocess.check_output(['git','-C','production/hubs/'+repo,'ls-tree','-r','--name-only',
                                       commit,'--','model-output/'+model]).decode()
        files = [Path(x) for x in raw.splitlines() if x.endswith(('.csv','.parquet'))]
        refs = [p.name[:10] for p in files if '2024-08-03'<=p.name[:10]<='2026-08-01' and p.stem[10:]=='-'+model]
        assert len(refs)==len(set(refs)) and '2025-11-22' in refs and not set(refs).intersection(GAP)
        for date in pd.date_range('2024-08-03','2026-08-01',freq='7D').strftime('%Y-%m-%d'):
            rows.append(dict(disease=disease,model=model,commit=commit,ref=date,hub_file=date in refs,
                             gap=date in GAP))
    pd.DataFrame(rows).to_csv(OUT/'hub-weeks.csv',index=False)


def summarize(weekly):
    keys = ['inputs','season','target']
    weeks = pd.read_csv(OUT/'hub-weeks.csv')
    d = weekly.copy()
    d['disease'] = d.target.str.split('_').str[1]
    d = d.merge(weeks.drop(columns=['model','commit']),on=['disease','ref'],how='left',validate='m:1')
    assert d.hub_file.notna().all() and d.wis.notna().all() and d.n.gt(0).all()
    assert not d.duplicated(keys+['ref','model']).any()
    assert d.groupby(keys+['ref']).n.nunique().eq(1).all()
    assert d.groupby(keys).model.nunique().eq(d.groupby(keys+['ref']).model.nunique().groupby(level=keys).min()).all()
    groups = {'all':d.n>0,'without_seven':~d.gap,'seven_only':d.gap,'hub_ensemble_dates':d.hub_file}
    rows = []
    metrics = ['wis']+(['logwis'] if 'logwis' in d else [])
    for name,take in groups.items():
        g = d[take].copy()
        for metric in metrics:
            g[metric] *= g.n
        by = g.groupby(keys+['model'])
        z = by[metrics+['n']].sum(min_count=1)
        z[metrics] = z[metrics].div(z.n,axis=0)
        rows.append(z.assign(weeks=by.size(),period=name).reset_index())
    return pd.concat(rows,ignore_index=True)


def fixed():
    pieces = []
    for view in ['archived','reported']:
        d = pd.read_csv(OUT/f'strict-{view}-issues.csv').rename(columns={'reference':'ref'})
        pieces.append(d[d.model.isin(['w0-0','w1-1','w0.5-0.5','w0.5-1'])].assign(inputs=view))
    result = summarize(pd.concat(pieces))
    result.to_csv(OUT/'hub-weeks-fixed.csv',index=False)
    pieces = []
    for file in sorted((ROOT/'rp16-coupling').glob('*-weekly.csv.gz')):
        first,second,view,_ = file.name.split('-')
        d = pd.read_csv(file).query("location!='US'")
        by = d.groupby(['ref','target','model'])
        pieces.append(by[['wis','logwis']].mean().assign(n=by.size(),season=first+'-'+second,inputs=view).reset_index())
    trees = summarize(pd.concat(pieces))
    trees.to_csv(OUT/'hub-weeks-flu-trees.csv',index=False)
    return result


def study(name):
    import json
    spec = json.loads((Path(__file__).parent/f'{name}.json').read_text())
    pieces = []
    for model in spec['candidates']:
        d = pd.read_csv(ROOT/name/'paired'/model/'issues.csv')
        assert d.name.eq(model).all()
        d = d[d.kind.isin(['mixture','parent_plus_mixture','half'])].copy()
        d['model'] = np.where(d.kind=='half','fixed-half',np.where(d.kind=='mixture',model,'parent+'+model))
        if pieces:
            d = d[d.kind!='half']
        for metric in ['wis','logwis']:
            d[metric] = d[metric+'_sum']/d.n
        pieces.append(d)
    result = summarize(pd.concat(pieces))
    result.to_csv(OUT/f'hub-weeks-{name}.csv',index=False)
    return result


if __name__=='__main__':
    if len(sys.argv)==1:
        calendar()
        result = fixed()
    else:
        result = study(sys.argv[1])
    print(result.query("inputs=='archived' and season=='2025-2026' and target.str.endswith('admissions')",
                       engine='python').pivot(index=['target','model'],columns='period',values='wis').round(3).to_string())

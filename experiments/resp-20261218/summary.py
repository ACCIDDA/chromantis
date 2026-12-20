"""Pool state/DC tasks within a season, keeping the two learning rates separate."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path('data/experiments/rp18-projections')
OUT = Path('output/resp-20261218')


def summarize(folder):
    week = pd.read_csv(folder/'weekly.csv.gz').query("location != 'US'")
    path = pd.read_csv(folder/'paths.csv.gz').query("location != 'US'")
    keys = ['target','model']
    models = {'native', 'matched'}
    group = folder.parents[1].name.split('-')[-1]
    if group in ('geography', 'architecture', 'reports'):
        models.update(['half','early'])
    if group in ('architecture', 'reports'):
        models.add('shift')
    if group == 'reports':
        models.add('half_shift')
    for data, extra in [(week,['horizon']), (path,[])]:
        assert set(data.model)==models
        counts = data.groupby(['issue','location','target',*extra]).model.agg(['size','nunique'])
        assert (counts==len(models)).all().all()
    result = week.groupby(keys).agg(tasks=('wis','size'), wis=('wis','mean'), logwis=('logwis','mean'),
                                   coverage50=('cover50','mean'), coverage90=('cover90','mean'),
                                   width90=('width90','mean'), median_bias=('bias','mean'))
    for label, keep in [('week0',week.horizon==0), ('late',week.horizon>=2),
                        ('late_rise',(week.horizon>=2)&week.rise)]:
        result[label+'_wis'] = week[keep].groupby(keys).wis.mean()
        result[label+'_n'] = week[keep].groupby(keys).size()
    result = result.join(path.groupby(keys)[['peak_wis','peak_week_rps']].mean())
    rises = path[path.rise].groupby(keys)
    result['rises'] = rises.size()
    result['reversal_brier'] = rises.decline_brier.mean()
    horizon = week.groupby(keys+['horizon']).agg(
        tasks=('wis','size'), wis=('wis','mean'), logwis=('logwis','mean'),
        median_bias=('bias','mean'), coverage50=('cover50','mean'),
        coverage90=('cover90','mean'), width90=('width90','mean'))
    return [t.reset_index().assign(recipe=folder.parent.name, season=folder.name)
            for t in (result, horizon)]


def report(name):
    files = sorted((ROOT/name).glob('*/*/paths.csv.gz'))
    if not files:
        print(name, 'no completed comparisons')
        return
    table, horizons = [pd.concat(rows, ignore_index=True)
                       for rows in zip(*(summarize(p.parent) for p in files))]
    # Mapping the draws must recover identical weekly benchmarks for every recipe.
    matched = table[table.model=='matched'].groupby(['season','target'])
    for _, rows in matched:
        for metric in ('wis','week0_wis','late_wis','coverage90'):
            np.testing.assert_allclose(rows[metric], rows[metric].iloc[0], atol=1e-8)
    table.to_csv(OUT/f'{name}-comparison.csv', index=False)
    horizons.to_csv(OUT/f'{name}-horizons.csv', index=False)
    print(name, len(files), 'completed season and recipe pairs')
    print(table.sort_values(['season','target','recipe','model']).round(5).to_string(index=False))


if __name__ == '__main__':
    for study in sys.argv[1:] or ['rp16-flu-pulse','rp16-rsv-pulse','rp16-covid-pulse']:
        report(study)

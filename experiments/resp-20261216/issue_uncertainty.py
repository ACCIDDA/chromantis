"""Paired sensitivity to changing the mix of weeks in existing state/DC scores.

Resample whole issue dates in four-week circular blocks within a season. The
end of July can wrap to August. These are descriptive 5th and 95th percentiles
conditional on one season and the fitted models. For short falls only show
deletion sensitivity, including the effect of dropping four consecutive issues.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('output/resp-20261216')
CACHE = Path('data/experiments/rp16-coupling')


def compare(data, pairs, metric='wis', **info):
    dates = pd.DatetimeIndex(data.ref.unique()).sort_values()
    assert (dates.diff()[1:] == pd.Timedelta(days=7)).all()
    n = len(dates)
    count = data.pivot(index='ref', columns='model', values='n').sort_index()
    means = data.pivot(index='ref', columns='model', values=metric).sort_index()
    assert count.notna().all().all() and count.nunique(axis=1).eq(1).all()
    assert np.isfinite(means.to_numpy()).all() and n > 4
    totals = means * count
    sums = totals.sum()
    tasks = int(count.iloc[:, 0].sum())
    if n >= 20:
        start = np.random.default_rng(1612).integers(n, size=(5000, (n + 3)//4))
        idx = ((start[:, :, None] + np.arange(4)) % n).reshape(len(start), -1)[:, :n]
        sample = pd.DataFrame(totals.to_numpy()[idx].sum(axis=1), columns=totals.columns)
    for model, base in pairs:
        row = dict(**info, metric=metric, model=model, baseline=base, issues=n, n=tasks,
                   score=sums[model]/tasks, reference_score=sums[base]/tasks,
                   change_pct=100*(sums[model]/sums[base]-1))
        for k in (1, 4):
            remaining = sums[[model, base]] - totals[[model, base]].rolling(k).sum().dropna()
            change = 100*(remaining[model]/remaining[base]-1)
            row[f'omit{k}_min'] = change.min()
            row[f'omit{k}_max'] = change.max()
        if n >= 20:
            change = 100*(sample[model]/sample[base]-1)
            row['block_p05'], row['block_p95'] = np.percentile(change, [5, 95])
        yield row


def fixed():
    for name in ['fall', 'season', 'strict-archived', 'strict-reported']:
        path = OUT/f'{name}-issues.csv'
        if not path.exists() and name.startswith('strict'):
            continue
        data = pd.read_csv(path).rename(columns={'reference':'ref', 'issue':'ref', 'fall':'season'})
        for (season, target), g in data.groupby(['season', 'target']):
            pairs = [('w0.5-0.5','w0-0'), ('w1-1','w0-0'), ('w0.5-1','w0.5-0.5'),
                     ('w1-1','w0.5-0.5')]
            if 'submitted' in g.model.values:
                pairs.extend((m,'submitted') for m in ['w0-0', 'w0.5-0.5', 'w1-1'])
            yield from compare(g, pairs, source=name, season=season, target=target)


def coupled():
    pairs = [(m,'neural') for m in ['tree', 'half', 'gaps', 'soft']] + [('gaps','tree')]
    for path in sorted(CACHE.glob('*.csv.gz')):
        first, last, view, kind = path.name.split('.')[0].split('-')
        scores = pd.read_csv(path)
        keys = ['ref','location'] + (['h'] if kind == 'weekly' else [])
        metrics = (['wis','logwis'] if kind == 'weekly' else
                   ['peak_week_rps','peak_wis','interior_brier','later_brier','total_wis'])
        for target, g in scores[scores.location != 'US'].groupby('target'):
            assert not g.duplicated(keys+['model']).any() and g.groupby(keys).size().eq(5).all()
            grouped = g.groupby(['ref','model'])
            weeks = grouped[metrics].mean().assign(n=grouped.size()).reset_index()
            for metric in metrics:
                if weeks[metric].isna().all():
                    continue
                yield from compare(weeks, pairs, metric, source=f'coupled-{view}',
                                   season=f'{first}-{last}', target=target)


if __name__ == '__main__':
    result = pd.DataFrame([*fixed(), *coupled()])
    result.to_csv(OUT/'issue-uncertainty.csv', index=False)
    print(result.groupby(['source','metric']).size())

"""Paired weekly and complete-window scores for rp11-path, against rp11-turn's small sampled network."""
import json
from pathlib import Path

import numpy as np

from summarize import Problem, STATE_NAMES, LEVELS, read_jobs, seed_state, summarize, scored


def path_scores(path, problem, season, support):
    with np.load(path) as f:
        c = list(f['target_names']).index('nhsn_flu_admissions')
        dates = f['target_dates'].astype('datetime64[D]')
        locations = f['locations'].astype(str)
        ref = f['context_end'].astype('datetime64[D]') + 7
        if not np.array_equal(dates, ref[:, None] + 7 * np.arange(12)):
            raise ValueError('Expected twelve successive target weeks')
        month = ref.astype('datetime64[M]').astype(int) % 12 + 1
        inside = (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season).all(1)
        use = (inside & ((month >= 10) | (month <= 5)))[:, None] & np.isin(locations, list(STATE_NAMES))
        use &= f['mask'][:, :, c].all(1)
        row, loc = np.nonzero(use)
        truth = f['truth'][:, :, c][row, :, loc]
        samples = f['samples'][:, :, :, c][row, :, :, loc]
    tasks = ref[row], locations[loc], truth
    if any(not np.array_equal(a, b) for a, b in zip(tasks, support.setdefault(season, tasks))):
        raise ValueError(f'Unmatched 12-week windows in {path}')
    if set(locations[loc]) != set(STATE_NAMES) or not np.isfinite(samples).all():
        raise ValueError(f'Incomplete or invalid draws in {path}')
    return evaluate(samples, truth)


def evaluate(samples, truth):
    # Rows are origin/location pairs. Preserve the week order within each draw.
    x = np.floor(samples.clip(min=0) + .5)
    values = []
    for statistic, scale in ((np.argmax, 'natural'), (np.max, 'log'), (np.sum, 'log')):
        q = np.quantile(statistic(x, axis=-1), LEVELS, axis=1).T
        values.append(scored(q, statistic(truth, axis=-1), scale).wis.mean())
    return values


def main():
    root = Path('data/experiments/rp11-path')
    reference = root.with_name('rp11-turn')
    problem = Problem.load(root / 'problem.json')
    study = json.loads((root / 'study.json').read_text())
    panels = [json.loads((r / 'experiment.json').read_text())['dataset_sha256'] for r in (root, reference)]
    if panels[0] != panels[1] or Problem.load(reference / 'problem.json').folds != problem.folds:
        raise ValueError('Different panel or folds')
    weekly, windows, results = {}, {}, {}
    for directory in (reference, root):
        for job in read_jobs(directory):
            name = job['name']
            if directory == reference and name != 'Ar.standard':
                continue
            scores = []
            for seed in study['seeds']:
                run, _, done = seed_state(directory, job['scenario'], seed)
                if not done:
                    raise ValueError(f'Incomplete {name} seed {seed}')
                folds = []
                for season in problem.folds:
                    path = run / f'eval_{season}/corrected/forecasts.npz'
                    row = summarize(path, problem, season, weekly)[:2]
                    if directory == root:
                        row += path_scores(path, problem, season, windows)
                    folds.append(row)
                scores.append(folds)
            results[name] = np.asarray(scores)
    print('WIS, lower is better. First four weeks overall and near peak (log admissions), '
          'then first maximum week, log maximum and log total in complete 12-week windows.')
    for i, season in enumerate(problem.folds):
        print(season, 'weekly tasks', len(weekly[season][1]), 'complete windows', len(windows[season][0]))
        for name, values in results.items():
            print(name, values[:, i].mean(0).round(5))
    print('Paired equal-season WIS differences and twice the standard error across seeds')
    pairs = [(name, 'Ar.standard') for name in study['candidates']] + list(study['parents'].items())
    for child, parent in pairs:
        base = results[parent]
        diff = (results[child][..., :base.shape[-1]] - base).mean(1)
        print(child, 'minus', parent, diff.mean(0).round(5), (2 * diff.std(0, ddof=1) / np.sqrt(len(diff))).round(5))


if __name__ == '__main__':
    main()

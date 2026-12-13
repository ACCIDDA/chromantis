"""Score intact flu paths. Optionally vary only the association of draws across weeks."""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize import Problem, STATE_NAMES, LEVELS, archived_fold, increment_pairs, loss_pairs, read_jobs, seed_state, summarize, scored


def path_scores(path, problem, season, support, weeks=12, dependence=False):
    with np.load(path) as f:
        c = list(f['target_names']).index('nhsn_flu_admissions')
        # Select the scoring horizon before checking completeness. The 12-week
        # forecast can have missing outcomes after a fully observed first month.
        dates = f['target_dates'][:, :weeks].astype('datetime64[D]')
        locations = f['locations'].astype(str)
        ref = f['context_end'].astype('datetime64[D]') + 7
        if not np.array_equal(dates, ref[:, None] + 7 * np.arange(weeks)):
            raise ValueError(f'Expected {weeks} successive target weeks')
        month = ref.astype('datetime64[M]').astype(int) % 12 + 1
        inside = (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season).all(1)
        use = (inside & ((month >= 10) | (month <= 5)))[:, None] & np.isin(locations, list(STATE_NAMES))
        use &= f['mask'][:, :weeks, c].all(1)
        row, loc = np.nonzero(use)
        truth = f['truth'][:, :weeks, c][row, :, loc]
        samples = f['samples'][:, :, :weeks, c][row, :, :, loc]
        if weeks > 4:
            later = f['quantiles'][:, :, 4:weeks, c].transpose(1, 3, 2, 0)[row, loc]
    tasks = ref[row], locations[loc], truth
    if any(not np.array_equal(a, b) for a, b in zip(tasks, support.setdefault(season, tasks))):
        raise ValueError(f'Unmatched {weeks}-week windows in {path}')
    if set(locations[loc]) != set(STATE_NAMES) or not np.isfinite(samples).all():
        raise ValueError(f'Incomplete or invalid draws in {path}')
    x = np.floor(samples.clip(min=0) + .5)
    values = evaluate(x, truth)
    if dependence:
        # One permutation per task and week, common across recipes and seeds on matched rows.
        # Sorting gives the opposite extreme where all weeks share a single percentile rank.
        values += evaluate(np.random.default_rng(427).permuted(x, axis=1), truth)
        values += evaluate(np.sort(x, axis=1), truth)
    if weeks > 4:
        values.append(scored(later.reshape(-1, len(LEVELS)), truth[:, 4:].ravel(), 'log').wis.mean())
    return values


def evaluate(x, truth):
    # Each row is one origin/location. Inputs are already rounded counts.
    values = []
    for statistic, scale in ((np.argmax, 'natural'), (np.max, 'log'), (np.sum, 'log')):
        q = np.quantile(statistic(x, axis=-1), LEVELS, axis=1).T
        values.append(scored(q, statistic(truth, axis=-1), scale).wis.mean())
    split = 2 if truth.shape[-1] == 4 else 4
    def change(y):
        return np.log1p(y[..., split:].max(-1)) - np.log1p(y[..., :split].max(-1))
    forecast, actual = change(x), change(truth)
    probability = (forecast > 0).mean(1)
    step = np.abs(np.diff(np.log1p(x), axis=-1)).mean(1)
    values += [scored(np.quantile(forecast, LEVELS, axis=1).T, actual, 'natural').wis.mean(),
               np.mean((probability - (actual > 0))**2),
               np.mean((step - np.abs(np.diff(np.log1p(truth), axis=-1)))**2)]
    return values


def main(experiment='rp11-path', dependence=False, archived=False, first_four=False):
    root = Path('data/experiments') / experiment
    problem = Problem.load(root / 'problem.json')
    weeks = 4 if first_four else len(problem.horizons)
    other = {'rp11-path': 'rp11-turn', 'rp11-path-shape': 'rp11-short-shape', 'rp11-path-peaks': 'rp11-short-peaks'}
    reference = root.with_name(other.get(experiment, experiment))
    study = json.loads((root / 'study.json').read_text())
    panels = [json.loads((r / 'experiment.json').read_text())['dataset_sha256'] for r in (root, reference)]
    if panels[0] != panels[1] or Problem.load(reference / 'problem.json').folds != problem.folds:
        raise ValueError('Different panel or folds')
    weekly, windows, results = {}, {}, {}
    for directory in dict.fromkeys((reference, root)):
        for job in read_jobs(directory):
            name = job['name']
            if directory != root and experiment == 'rp11-path' and name != 'Ar.standard':
                continue
            scores = []
            for seed in study['seeds']:
                run, _, done = seed_state(directory, job['scenario'], seed)
                if not done:
                    raise ValueError(f'Incomplete {name} seed {seed}')
                folds = []
                for season in problem.folds:
                    folder = archived_fold(directory, run, season) if archived else run / f'eval_{season}'
                    path = folder / 'corrected/forecasts.npz'
                    row = summarize(path, problem, season, weekly)[:2]
                    # The original rp11-turn reference saved quantiles only.
                    if directory == root or (first_four and experiment != 'rp11-path'):
                        row += path_scores(path, problem, season, windows, weeks, dependence)
                    folds.append(row)
                scores.append(folds)
            results[name] = np.asarray(scores)
    print('Archived without gap filling.' if archived else 'Original evaluation inputs.')
    print('Lower is better. First four weeks overall and near peak (log admission WIS).')
    split = 2 if weeks == 4 else 4
    print(f'Complete {weeks}-week paths. WIS for first maximum week, log maximum, log total and difference in '
          f'log maxima after vs through week {split}. Then Brier score for a higher later maximum and '
          'mean squared error of expected absolute weekly log changes.')
    if dependence:
        print('Six path scores in order for intact draws, shuffled draws and equal ranks across weeks.')
    if weeks > 4:
        print(f'Last column is weekly log admission WIS for weeks 5–{weeks} in complete windows.')
    if reference != root and (not first_four or experiment == 'rp11-path'):
        print('Four-week reference fits are compared on weekly WIS only.')
    for i, season in enumerate(problem.folds):
        print(season, 'weekly tasks', len(weekly[season][1]), 'complete windows', len(windows[season][0]))
        for name, values in results.items():
            print(name, values[:, i].mean(0).round(5))
    print('Paired equal-season score differences and twice the standard error across seeds')
    if dependence:
        for name in study['candidates']:
            a = results[name]
            for label, j in [('shuffled', 8), ('equal-rank', 14)]:
                diff = (a[..., 2:8] - a[..., j:j+6]).mean(1)
                print(name, 'intact minus', label, diff.mean(0).round(5),
                      (2 * diff.std(0, ddof=1) / np.sqrt(len(diff))).round(5))
    pairs = list(study['parents'].items())
    pairs.extend(loss_pairs(study['candidates']))
    pairs.extend(increment_pairs(study['candidates']))
    pairs += [(k.replace('.free', '.gradual'), k) for k in study['parents'] if k.endswith('.free')]
    if experiment == 'rp11-log-paths':
        pairs += [(k, k.replace('.delay.', '.usual.')) for k in study['candidates']
                  if '.delay.' in k and not k.endswith('.standard')]
        pairs += [(k, k.replace('.free', '.increments')) for k in study['parents'] if k.endswith('.free')]
        pairs += [(k, k.replace('.gradual', '.standard')) for k in study['parents'] if k.endswith('.gradual')]
    if experiment == 'rp11-path-shape':
        for name in study['candidates']:
            rate, head, *loss = name.split('.')
            pairs.append((name, f'short.{rate}.{head}'))
            if loss and head != 'plain':
                pairs.append((name, f'{rate}.plain.{loss[0]}'))
            if loss and head == 'gradual':
                pairs.append((name, f'{rate}.free.{loss[0]}'))
            if loss == ['energy']:
                pairs.append((name, f'{rate}.{head}.peak2'))
    elif experiment == 'rp11-path-peaks':
        for name in study['candidates']:
            rate, head, window = name.split('.')
            pairs.append((name, f'short.{rate}.{head}'))
            if head == 'gradual':
                pairs.append((name, f'{rate}.plain.{window}'))
            if window == 'half':
                pairs.append((name, f'{rate}.{head}.first'))
    elif reference != root:
        pairs += [(name, 'Ar.standard') for name in study['candidates']]
    else:
        pairs += [(name, name.split('.')[0] + '.standard.state') for name in study['candidates']
                  if name.endswith('.state') and not name.endswith('.standard.state')]
    for child, parent in dict.fromkeys(pairs):
        base = results[parent]
        diff = (results[child][..., :base.shape[-1]] - base).mean(1)
        print(child, 'minus', parent, diff.mean(0).round(5), (2 * diff.std(0, ddof=1) / np.sqrt(len(diff))).round(5))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', default='rp11-path')
    parser.add_argument('--dependence', action='store_true')
    parser.add_argument('--archived', action='store_true')
    parser.add_argument('--first-four', action='store_true',
                        help='Score four-week path outcomes for both short and long forecasts on identical windows')
    main(**vars(parser.parse_args()))

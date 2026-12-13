"""After planner status or rank, run .venv/bin/python experiments/resp-20261211/joint_summary.py [rp11-joint] [--full]."""
import argparse
import csv
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from chromantis.data.geography import STATE_NAMES
from chromantis.evaluation.standard import LEVELS, quantile_scores
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from summarize import archived_fold, interval_metrics, print_intervals

DISEASES = ('flu', 'covid', 'rsv')


def peak_dates(root, problem):
    # The first Saturday can have no forecast because its context ends in the previous fold.
    # Include it in the retrospective peak definition, without adding any forecast tasks.
    config = json.loads((root / 'experiment.json').read_text())
    if sha256(config['dataset']) != config['dataset_sha256']:
        raise ValueError('Expected unchanged evaluation panel')
    with np.load(config['dataset']) as panel:
        dates = panel['dates'].astype('datetime64[D]')
        locs = panel['locations'].astype(str)
        names = list(panel['target_names'].astype(str))
        truth = panel['targets']
    labels = problem.fold_labels(dates)
    peaks = {}
    for season in problem.folds:
        take = labels == season
        for disease in DISEASES:
            signal = f'nhsn_{disease}_admissions'
            values = truth[take, :, names.index(signal)]
            dates_by_loc = dates[take][np.nanargmax(values, axis=0)]
            peaks[season, signal] = dict(zip(locs, dates_by_loc))
    return peaks


def has_history(f, problem, signal):
    """Any visible admission in the model's lookback at this disease's deadline."""
    hub = problem.target_hubs[problem.targets.index(signal)]
    channel = list(f['input_names']).index(signal)
    return f[f'available_{hub}'][:, :, channel].any(axis=1)[:, None, :]


def scores(path, problem, season, support, peaks, full, intervals=False, start_month=10, require_history=False):
    with np.load(path) as f:
        q, y, valid = f['quantiles'], f['truth'], f['mask'].astype(bool)
        levels, names = f['quantile_levels'], list(f['target_names'])
        dates = f['target_dates'].astype('datetime64[D]')
        ref = f['context_end'].astype('datetime64[D]') + 7
        locs = f['locations'].astype(str)
        if require_history:
            for disease in DISEASES:
                signal = f'nhsn_{disease}_admissions'
                valid[:, :, names.index(signal)] &= has_history(f, problem, signal)
    if tuple(names) != problem.targets or not np.array_equal(levels, LEVELS):
        raise ValueError(f'Unexpected targets or quantile levels in {path}')
    if not np.array_equal(dates, ref[:, None] + 7 * np.arange(4)):
        raise ValueError(f'Expected Hub horizons 0–3 in {path}')
    valid &= (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season)[..., None, None]
    tasks = locs, dates, valid, y[valid]
    if any(not np.array_equal(a, b) for a, b in zip(tasks, support.setdefault(season, tasks))):
        raise ValueError(f'Unmatched evaluation tasks or outcomes in {path}')
    month = ref.astype('datetime64[M]').astype(int) % 12 + 1
    window = (full | (month >= start_month) | (month <= 5))[:, None, None] & np.isin(locs, list(STATE_NAMES))
    rows, counts = [], []
    for disease in DISEASES:
        metrics, sizes = [], []
        for signal in (f'nhsn_{disease}_admissions', f'nssp_{disease}_proportion'):
            c = names.index(signal)
            seen, truth = valid[:, :, c], y[:, :, c]
            use = window & seen
            if set(locs[use.any((0, 1))]) != set(STATE_NAMES):
                raise ValueError(f'Incomplete state/DC data for {signal} in {path}')
            forecast, observed = q[:, :, :, c][:, use].astype(float), truth[use].astype(float)
            count = problem.target_units[c] == 'count'
            if count:
                forecast, observed = np.log1p(forecast.clip(min=0)), np.log1p(observed)
            wis = quantile_scores(forecast.T, observed, levels).wis.to_numpy()
            if not np.isfinite(wis).all():
                raise ValueError(f'Nonfinite {signal} WIS in {path}')
            metrics.append(wis.mean() * (1 if count else 10000))
            sizes.append(len(wis))
            if count:
                # Peak over the full held-out season, even for summer COVID peaks.
                peak = np.array([peaks[season, signal][loc] for loc in locs])
                near = np.abs((dates[..., None] - peak).astype(int)) <= 14
                metrics.append(wis[near[use]].mean() if near[use].any() else np.nan)
                sizes.append(int(near[use].sum()))
                if intervals:
                    metrics = interval_metrics(forecast, observed, near[use])
                    break
        rows.append(metrics)
        counts.append(sizes)
    return np.array(rows), counts


def read_scores(root, problem, study, support, full, raw, intervals, archived, dec_may, outage, require_history=False):
    peaks = peak_dates(root, problem)
    results, counts = {}, {}
    with (root / 'runs.csv').open() as stream:
        # The planner atomically replaces runs.csv as workers finish. Take a snapshot
        # before reading forecast arrays to avoid stale NFS handles during a live run.
        for run in list(csv.DictReader(stream)):
            name, seed = run['name'], int(run['seed'])
            if run['status'] != 'complete':
                continue
            if (name, seed) in results or run['scenario'] != Scenario.from_string(study['candidates'][name]).scenario_string:
                raise ValueError(f'Duplicate run or scenario mismatch for {name} seed {seed}')
            folds = []
            for season in problem.folds:
                attempt = root / run['attempt']
                folder = archived_fold(root, attempt, season, outage) if archived or outage else attempt / f'eval_{season}'
                path = folder / ('' if raw else 'corrected') / 'forecasts.npz'
                values, counts[season] = scores(path, problem, season, support, peaks, full, intervals,
                                                12 if dec_may else 10, require_history)
                folds.append(values)
            results[name, seed] = np.stack(folds)
    return results, counts


def check_inputs(study, own):
    if study['seeds'] != own['seeds'] or study['candidates'].keys() != own['candidates'].keys():
        raise ValueError('Expected the same designs and seeds for both input sets')
    for name, spec in study['candidates'].items():
        baseline = Scenario.from_string(spec)
        restricted = Scenario.from_string(own['candidates'][name])
        if (baseline.fit_partition != 'pathogen' or baseline.pathogen_inputs
                or replace(baseline, pathogen_inputs=True) != restricted):
            raise ValueError(f'Expected only other disease histories to change for {name}')


def main(experiment='rp11-joint', full=False, raw=False, intervals=False, archived=False, dec_may=False,
         outage=False, compare_inputs=False, require_history=False):
    root = Path('data/experiments') / experiment
    problem = Problem.load(root / 'problem.json')
    study = json.loads((root / 'study.json').read_text())
    if problem.id != 'us-respiratory-joint-short-term-coverage' or problem.evaluation_draws != 1:
        raise ValueError('Expected the joint respiratory problem with archived inputs')
    support = {}
    options = support, full, raw, intervals, archived, dec_may, outage, require_history
    if compare_inputs:
        other = root.with_name(experiment + '-own')
        own = json.loads((other / 'study.json').read_text())
        check_inputs(study, own)
        if (Problem.load(other / 'problem.json').hash != problem.hash or
                len({json.loads((p / 'experiment.json').read_text())['dataset_sha256'] for p in (root, other)}) != 1):
            raise ValueError('Different evaluation panels or problems')
    results, counts = read_scores(root, problem, study, *options)
    if compare_inputs:
        restricted, _ = read_scores(other, problem, own, *options)
        results.update({(name + '.own', seed): value for (name, seed), value in restricted.items()})
        print('Separate networks retrained with own disease histories only vs all six series.'
              ' Same reporting simulator, labels and tree inputs.')

    window = 'all available reference dates (secondary)' if full else 'October–May (primary)'
    if dec_may:
        window = 'December–May (secondary)'
    if require_history:
        print('Secondary comparison restricted to admission forecasts with some admission history for that disease and location. ED tasks unchanged.')
        window = window.replace('primary', 'secondary')
    print(('Replayed without admissions or gap filling,' if outage else
           'Replayed without gap filling,' if archived else 'Archived inputs with gap filling,') +
          (' without tree adjustments.' if raw else ' with tree adjustments.'))
    print(f'States/DC, {window}, horizons 0–3.')
    if intervals:
        print('Admissions overall and peak ±14 days. Fraction covered, misses in each tail and 90% width in log(1 + admissions).')
    else:
        print('Log admissions, peak ±14 days, ED share ×10000. Lower WIS is better.')
    print('Tasks in that order. Peaks use all observed weeks of each held-out season, including summer.')
    for season, size in counts.items():
        print(season, dict(zip(DISEASES, size)))
    print('Child / parent by season and equal-season mean. Paired 2 SE reflects seed variation only.')
    pairs = list(study['parents'].items())
    for child in study['candidates']:
        family, arm = child.rsplit('.', 1)
        if experiment in ('rp11-joint-design', 'rp11-joint-design-own'):
            for variant, reference in [('-gru-', '-mlp-'), ('-national-', '-neighbors-'),
                                       ('-levels.', '-quantiles.'), ('-turn.', '-levels.'),
                                       ('-turn.', '-quantiles.')]:
                if variant in child:
                    pairs.append((child, child.replace(variant, reference)))
        if arm in ('shared', 'separate-heads'):
            pairs.append((child, family + '.independent'))
        if experiment == 'rp11-joint-rsv-repeat' and '-neighbors-' in family:
            pairs.append((child, child.replace('-neighbors-', '-national-')))
            if family.endswith('mask10') and arm == 'shared':
                pairs.append((child, family.split('-')[0] + '-national-mask0.independent'))
        if arm == 'separate-heads' or arm.startswith('specific'):
            pairs.append((child, family + '.shared'))
        if '-outage-' in family:
            pairs.append((child, child.replace('-outage-', '-usual-')))
        if '-shift-state' in family:
            pairs.append((child, child.replace('-shift-', '-exact-')))
            pairs.append((child, child.replace('-shift-state', '-exact-plain')))
        if family.endswith('-ed') and family[:-3] + '-default.' + arm in study['candidates']:
            pairs.append((child, family[:-3] + '-default.' + arm))
    # A common design can be fitted separately for each disease. Match the treatment
    # suffix within a study, including any calendar, masking or release-delay variant.
    families = ('flu-B', 'covid-T', 'rsv-Bw')
    for left, right in combinations(families, 2):
        for name in study['candidates']:
            if name.startswith(left) and name.endswith('.independent'):
                other = right + name[len(left):]
                if other in study['candidates']:
                    pairs.append((name, other))
    pairs = list(dict.fromkeys(pairs))
    if compare_inputs:
        pairs = [(name + '.own', name) for name in study['candidates']]
    incomplete = False
    for child, parent in pairs:
        seeds = [s for s in study['seeds'] if (child, s) in results and (parent, s) in results]
        print(f'{child} vs {parent}, paired seeds {seeds}')
        if len(seeds) != len(study['seeds']):
            print('INCOMPLETE, missing pairs', sorted(set(study['seeds']) - set(seeds)))
            incomplete = True
        if not seeds:
            continue
        a, b = [np.stack([results[name, s] for s in seeds]) for name in (child, parent)]
        for i, disease in enumerate(DISEASES):
            if intervals:
                print(disease)
                print_intervals(a[:, :, i], b[:, :, i], problem.folds)
                continue
            for j, metric in enumerate(('admissions', 'peak', 'ED')):
                one, two = a[:, :, i, j], b[:, :, i, j]
                delta = (one - two).mean(1)
                factor = 100 / two.mean() if two.mean() > 0 else np.nan
                se = 2 * delta.std(ddof=1) * factor / np.sqrt(len(seeds)) if len(seeds) > 1 else np.nan
                splits = '  '.join(f'{s} {x:.4f}/{y:.4f}' for s, x, y in zip(problem.folds, one.mean(0), two.mean(0)))
                print(f'  {disease:5s} {metric:10s} {splits}  mean {one.mean():.4f}/{two.mean():.4f} '
                      f'{factor*delta.mean():+.2f}%  2 SE {se:.2f}%')
    return int(incomplete)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', default='rp11-joint')
    window = parser.add_mutually_exclusive_group()
    window.add_argument('--full', action='store_true')
    window.add_argument('--dec-may', action='store_true')
    parser.add_argument('--raw', action='store_true')
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--archived', action='store_true')
    replay.add_argument('--outage', action='store_true')
    parser.add_argument('--intervals', action='store_true')
    parser.add_argument('--require-history', action='store_true', help='Exclude admission tasks with no visible admission history')
    parser.add_argument('--compare-inputs', action='store_true',
                        help='Pair rp11-joint-design-own against rp11-joint-design for each architecture and seed')
    args = parser.parse_args()
    if args.require_history and args.outage:
        parser.error('The full outage hides every admission history')
    sys.exit(main(**vars(args)))

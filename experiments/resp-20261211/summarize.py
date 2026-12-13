"""Compare saved weekly flu forecasts, pooling disjoint seeds of the same problem.

From the campaign root run .venv/bin/python experiments/resp-20261211/summarize.py EXPERIMENT [EXPERIMENT ...]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from chromantis.data.geography import STATE_NAMES
from chromantis.evaluation.ensembles import combine
from chromantis.evaluation.standard import LEVELS, scored
from chromantis.experiment.planner import read_jobs, replay_folder, seed_state
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem


def archived_fold(root, attempt, season, outage=False, *, ed_delay=False):
    if outage and ed_delay:
        raise ValueError('Select a single reporting gap')
    inputs = 'ed-delay' if ed_delay else 'outage' if outage else 'archived'
    folder = replay_folder(root, attempt, inputs) / f'eval_{season}'
    # Check the raw input masks. Tree adjustment can clear fill flags on the newest reports.
    with np.load(attempt / f'eval_{season}/forecasts.npz') as original, np.load(folder / 'forecasts.npz') as strict:
        for key in ('target_dates', 'context_end', 'locations', 'target_names', 'truth', 'mask'):
            if not np.array_equal(original[key], strict[key]):
                raise ValueError(f'Changed {key} during archived replay in {folder}')
        deadlines = [k for k in original.files if k.startswith('forecast_cutoff_utc_')]
        if not deadlines:
            raise ValueError(f'No Hub deadlines in {folder}')
        for deadline in deadlines:
            hub = deadline.removeprefix('forecast_cutoff_utc_')
            filled, available = f'filled_{hub}', f'available_{hub}'
            expected = original[available] & ~original[filled]
            if outage:
                expected[:, :, [str(name).endswith('_admissions') for name in original['target_names']]] = False
            if ed_delay:
                ed = np.char.startswith(original['input_names'].astype(str), 'nssp_')
                if not ed.any() or not np.array_equal(strict['input_names'], original['input_names']):
                    raise ValueError('Expected matching ED channels')
                expected[:, -1, ed] = False
            if (not np.array_equal(strict[deadline], original[deadline]) or strict[filled].any()
                    or not np.array_equal(strict[available], expected)):
                raise ValueError(f'Unexpected archive mask or deadline for {hub} in {folder}')
    return folder


def tasks(path, problem, season, support, signal='nhsn_flu_admissions', start_month=10):
    with np.load(path) as f:
        if not np.array_equal(f['quantile_levels'], LEVELS):
            raise ValueError(f'Unexpected quantile levels in {path}')
        channel = list(f['target_names']).index(signal)
        y = f['truth'][:, :4, channel]
        q = f['quantiles'][:, :, :4, channel]
        valid = f['mask'][:, :4, channel].astype(bool)
        dates = f['target_dates'][:, :4].astype('datetime64[D]')
        ref = f['context_end'].astype('datetime64[D]') + 7
        locs = f['locations'].astype(str)

    if not np.array_equal(dates, ref[:, None] + 7 * np.arange(4)):
        raise ValueError(f'Expected Hub horizons 0–3 in {path}')
    valid &= (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season)[..., None]
    month = ref.astype('datetime64[M]').astype(int) % 12 + 1
    keep = valid & np.isin(locs, list(STATE_NAMES)) & ((month >= start_month) | (month <= 5))[:, None, None]
    if keep.any(axis=(0, 1)).sum() != 51:
        raise ValueError(f'Incomplete state/DC coverage in {path}')
    # All draws, seeds and recipes must have identical observations and available tasks.
    peak = dates.ravel()[np.where(valid, y, -np.inf).reshape(-1, len(locs)).argmax(axis=0)]
    # Models with different lookbacks or forecast lengths can have extra off-season origins.
    # Require identical scored tasks and peak dates, including identical labels.
    row, horizon, location = np.nonzero(keep)
    data = locs, ref[row], horizon, location, y[keep], peak[location]
    if any(not np.array_equal(a, b) for a, b in zip(data, support.setdefault(season, data))):
        raise ValueError(f'Different evaluation tasks or labels in {path}')
    gap = (dates[..., None] - peak)[keep].astype(int)
    return q[:, keep], y[keep], gap


def mixture(members):
    # Reuse the production CDF mixture, in chunks to limit memory on CPU nodes.
    q = np.stack(members)
    chunks = []
    for start in range(0, q.shape[-1], 512):
        values = q[:, :, None, start:start + 512]
        chunks.append(combine([dict(channels=[0], values=values)], 0, 'mixture'))
    return np.floor(np.concatenate(chunks, axis=-1) + .5)


def metrics(q, y, gap):
    wis = scored(q.T, y, 'log').wis.to_numpy()
    if not np.isfinite(wis).all() or gap.min() >= -14 or gap.max() <= 14 or not (abs(gap) <= 14).any():
        raise ValueError('Invalid scores or missing epidemic phases')
    return [wis.mean(), wis[abs(gap) <= 14].mean(), wis[gap < -14].mean(), wis[gap > 14].mean()]


def interval_metrics(q, y, near):
    """Log admissions, [levels, tasks]. Keep ties inside the interval for count outcomes."""
    lo, q1, q3, hi = q[[np.flatnonzero(np.isclose(LEVELS, p)).item() for p in (.05, .25, .75, .95)]]
    if not (np.isfinite(q).all() and np.isfinite(y).all() and ((lo <= q1) & (q1 <= q3) & (q3 <= hi)).all()):
        raise ValueError('Missing outcomes or invalid admission quantiles')
    stats = np.stack([(q1 <= y) & (y <= q3), (lo <= y) & (y <= hi), y < lo, y > hi, hi - lo])
    return np.stack([stats.mean(1), stats[:, near].mean(1) if near.any() else np.full(5, np.nan)])


def print_intervals(a, b, seasons):
    for j, phase in enumerate(('all', 'peak ±14d')):
        for i, metric in enumerate(('cover50', 'cover90', 'below05', 'above95', 'logWidth90')):
            one, two = a[:, :, j, i], b[:, :, j, i]
            delta = (one - two).mean(1)
            se = 2 * delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else np.nan
            splits = '  '.join(f'{s} {x:.4f}/{y:.4f}' for s, x, y in zip(seasons, one.mean(0), two.mean(0)))
            print(f'  {phase:10s} {metric:10s} {one.mean():.4f}/{two.mean():.4f}  '
                  f'{delta.mean():+.4f}  2 SE {se:.4f}  {splits}')


def summarize(path, problem, season, support, intervals=False, start_month=10):
    q, y, gap = tasks(path, problem, season, support, start_month=start_month)
    if intervals:
        return interval_metrics(np.log1p(q.astype(float).clip(min=0)), np.log1p(y.astype(float)), abs(gap) <= 14)
    return metrics(q, y, gap)


def increment_pairs(names):
    for name in names:
        if name.endswith('.increments'):
            yield name, name.replace('.increments', '.standard')
            yield name, name.replace('.increments', '.levels')
        if name.endswith('.free') and name.replace('.free', '.increments') in names:
            yield name, name.replace('.free', '.standard')
        if name.startswith('Bq.exact.') and 'Bq.shift.increments' in names:
            yield name, name.replace('.exact.', '.shift.')


def loss_pairs(names):
    """Cross peak and continuation supervision while holding the decoder and learning rate fixed."""
    for name in names:
        for child, parent in [('both', 'peak'), ('both', 'continuation'),
                              ('peak', 'weekly'), ('continuation', 'weekly')]:
            if f'.{child}.' in name:
                base = name.replace(f'.{child}.', f'.{parent}.')
                if base in names:
                    yield name, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='+')
    parser.add_argument('--intervals', action='store_true')
    parser.add_argument('--archived', action='store_true', help='Replay saved models with no archive gap fills')
    parser.add_argument('--dec-may', action='store_true', help='Exclude October and November archive gaps')
    args = parser.parse_args()
    parents, scenarios, support, results, planned = {}, {}, {}, {}, set()
    inputs = None
    for exp in args.experiments:
        root = Path('data/experiments') / exp
        study = json.loads((root / 'study.json').read_text())
        problem = Problem.load(root / 'problem.json')
        identity = problem.hash, json.loads((root / 'experiment.json').read_text())['dataset_sha256']
        if inputs and inputs != identity:
            raise ValueError('Pool only experiments with the same problem and panel')
        inputs = identity
        for child, parent in study['parents'].items():
            if parents.setdefault(child, parent) != parent:
                raise ValueError(f'Inconsistent parent for {child}')
        jobs = {job['name']: job for job in read_jobs(root)}
        for name, spec in study['candidates'].items():
            scenario = Scenario.from_string(spec)
            if scenarios.setdefault(name, scenario) != scenario or jobs[name]['scenario'] != scenario.scenario_string:
                raise ValueError(f'Inconsistent scenario for {name}')
            view = scenario.forecast_view
            for seed in study['seeds']:
                key = name, seed
                if key in planned:
                    raise ValueError(f'Overlapping seed {seed} for {name}')
                planned.add(key)
                attempt, record, done = seed_state(root, jobs[name]['scenario'], seed)
                if not done:
                    print(f'INCOMPLETE {exp} {name} seed {seed} ({record["status"]})')
                    continue
                try:
                    folds = []
                    for season in problem.folds:
                        folder = archived_fold(root, attempt, season) if args.archived else attempt / f'eval_{season}'
                        paths = [folder] + [folder / f'draw-{d}' for d in range(1, problem.evaluation_draws)]
                        folds.append(np.mean([summarize(p / ('' if view == 'raw' else view) / 'forecasts.npz',
                                                        problem, season, support, args.intervals, 12 if args.dec_may else 10)
                                              for p in paths], axis=0))
                    results[key] = np.array(folds)
                except FileNotFoundError as exc:
                    print(f'INCOMPLETE {exc.filename}')

    mode = 'replayed without archive fills' if args.archived else problem.evaluation_inputs
    print(f'{problem.id}, {mode} inputs, held out {", ".join(problem.folds)}')
    print('December–May (secondary)' if args.dec_may else 'October–May (primary)')
    if args.intervals:
        print('State/DC admissions. Fraction covered, fraction outside each tail and 90% width in log(1 + admissions).')
    else:
        print('State/DC log-admission WIS, lower is better.')
    print('Equal seasons. 2 SE covers seed variation only.')
    incomplete = len(results) != len(planned)
    pairs = list(parents.items())
    pairs.extend(loss_pairs(scenarios))
    pairs.extend(increment_pairs(scenarios))
    # Directly isolate whether holidays move when the annual calendar is perturbed.
    pairs += [(k, k.replace('.fixed', '.both')) for k in parents if k.endswith('.fixed')]
    pairs += [(k, k.split('.')[0] + '.standard') for k, p in parents.items() if p.endswith('.growth')]
    pairs += [(k.replace('.free', '.gradual'), k) for k in parents if k.endswith('.free')]
    pairs += [(k, k.replace('.delay.', '.usual.')) for k in scenarios if '.delay.' in k]
    pairs += [(k, k.replace('.free', '.increments')) for k in parents
              if k.endswith('.free') and k.replace('.free', '.increments') in scenarios]
    pairs += [(k, k.replace('.gradual', '.standard')) for k in parents
              if k.endswith('.gradual') and k.replace('.gradual', '.standard') in scenarios]
    pairs += [(k, k.replace('.ordered', '.average')) for k in parents if k.endswith('.ordered')]
    if 'ArExact.12.ordered' in scenarios:
        pairs += [('Ar.12.ordered', ref) for ref in ('Bq.12', 'B.12')]
        pairs += [(k, k.replace('ArExact.', 'Ar.')) for k in scenarios if k.startswith('ArExact.')]
    pairs += [(k, k.replace('.excess', '.full')) for k in parents if k.endswith('.excess')]
    # Check whether a longer season summary improves on the original short-history parent.
    pairs += [(k, p.replace('.24', '.12')) for k, p in parents.items()
              if p.endswith('.24') and p.replace('.24', '.12') in scenarios]
    for child in parents:
        if child.endswith('.split'):
            family, code, _ = child.split('.')
            pairs += [(child, parent) for parent in (family + '.12', family + '.recent',
                      family + '.' + code + '.12', family + '.' + code + '.24')]
    # Hold one factor fixed when comparing the transition and its auxiliary loss.
    for family in ('Ar', 'Bq'):
        for new, base in [('turn', 'abrupt'), ('smooth', 'gradual'), ('turn', 'supervised'),
                          ('smooth', 'supervised'), ('smooth', 'turn'), ('gradual', 'abrupt')]:
            child, parent = f'{family}.{new}', f'{family}.{base}'
            if child in scenarios and parent in scenarios:
                pairs.append((child, parent))
    for child, parent in dict.fromkeys(pairs):
        expected = {s for name, s in planned if name == child}
        paired = sorted(s for s in expected if (child, s) in results and (parent, s) in results)
        print(f'{child} vs {parent}, {len(paired)}/{len(expected)} paired seeds')
        if not expected or len(paired) != len(expected):
            print('INCOMPLETE, missing pairs', sorted(expected.difference(paired)))
            incomplete = True
        if not paired:
            continue
        a, b = [np.stack([results[name, s] for s in paired]) for name in (child, parent)]
        if args.intervals:
            print_intervals(a, b, problem.folds)
            continue
        for j, phase in enumerate(('all', 'peak ±14d', 'before', 'after')):
            delta = (a - b)[:, :, j].mean(axis=1)
            scale = 100 / b[:, :, j].mean()
            se2 = 2 * delta.std(ddof=1) * scale / np.sqrt(len(paired)) if len(paired) > 1 else np.nan
            diff = (a[:, :, j] - b[:, :, j]) * 100 / b[:, :, j].mean(0)
            se = 2 * diff.std(0, ddof=1) / np.sqrt(len(paired)) if len(paired) > 1 else np.full(diff.shape[1], np.nan)
            splits = '  '.join(f'{s} {x:.4f}/{y:.4f} ({d:+.2f}%, 2 SE {unc:.2f}%)' for s, x, y, d, unc in
                               zip(problem.folds, a[:, :, j].mean(0), b[:, :, j].mean(0), diff.mean(0), se))
            print(f'  {phase:10s} {a[:, :, j].mean():.4f}/{b[:, :, j].mean():.4f}  '
                  f'{delta.mean()*scale:+.2f}%  2 SE {se2:.2f}%  {splits}')
    return int(incomplete)


if __name__ == '__main__':
    sys.exit(main())

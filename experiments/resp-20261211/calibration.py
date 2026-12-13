"""Check admission intervals conditional on reports visible at the forecast deadline.

Run on a completed main study, optionally naming specific configurations. The
forecast inputs can contain gap fills, but the grouping variable never does.
Use --mixture to combine forecasts across all seeds before scoring each model.
For simulated reports, score each draw separately before averaging. Only the
archived studies have observed report histories for the trend groups.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import LEVELS, Problem, archived_fold, read_jobs, seed_state, scored, tasks, mixture
from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.provenance import sha256


def trend(values, available):
    # Compare totals for the latest two weeks with the two before. One admission
    # stabilizes the ratio for small counts. Missing rows retain their own group.
    change = np.log1p(values[2:].sum(0)) - np.log1p(values[:2].sum(0))
    return np.select([~available.all(0), change >= np.log(1.2), change <= -np.log(1.2)],
                     ['missing', 'rising', 'falling'], default='stable')


def archived_groups(panel, problem, index):
    hub = problem.target_hubs[index]
    histories = episodes(for_hub(panel, hub), problem, problem.targets, 4, 'archived',
                         horizons=(1,), require_labels=False)
    groups = {}
    for e in histories:
        labels = trend(e['values'][:, index], e['available'][:, index])
        ref = np.datetime64(e['context_dates'][-1], 'D') + 7
        if ref in groups:
            raise ValueError('Multiple issuances map to one reference date')
        groups[ref] = dict(zip(e['locations'], labels))
    return groups


def aligned_groups(history, support):
    locs, ref, _, loc, *_ = support
    return np.array([history.get(d, {}).get(locs[i], 'missing') for d, i in zip(ref, loc)])


def empty_history(path, hub, signal, support, exclude_fills):
    locs, ref, _, loc, *_ = support
    with np.load(path) as f:
        channel = list(f['input_names']).index(signal)
        dates = f['context_end'].astype('datetime64[D]') + 7
        rows = np.searchsorted(dates, ref)
        if (not np.all(dates[1:] > dates[:-1]) or not np.array_equal(dates[rows], ref)
                or not np.array_equal(f['locations'].astype(str), locs)):
            raise ValueError(f'Cannot align archived reports in {path}')
        visible = f[f'available_{hub}'][:, :, channel]
        if exclude_fills:
            visible &= ~f[f'filled_{hub}'][:, :, channel]
        return ~visible.any(axis=1)[rows, loc]


def main(experiment, *names, pool=False, archived=False, pair=False, outage=False):
    root = Path('data/experiments') / experiment
    config = json.loads((root / 'experiment.json').read_text())
    problem = Problem.load(root / 'problem.json')
    simulated = problem.evaluation_inputs == 'prescribed'
    if simulated and (archived or outage):
        raise ValueError('Archive replays require historical reports')
    if problem.evaluation_inputs not in ('reported', 'prescribed') or sha256(config['dataset']) != config['dataset_sha256']:
        raise ValueError('Expected original panel and reported or prescribed inputs')
    panel = None if simulated or outage else load(config['dataset'])
    jobs = {job['name']: job for job in read_jobs(root)}
    seeds = json.loads((root / 'study.json').read_text())['seeds']
    if pair and (len(names) != 2 or names[0] == names[1] or len(seeds) % 2):
        raise ValueError('Use two distinct configurations and an even seed count for --pair')
    pool = pool or pair
    if pool and (len(set(seeds)) != len(seeds) or any(set(jobs[n]['seeds']) != set(seeds) for n in names or jobs)):
        raise ValueError('Use the same distinct seeds in every mixture')
    groups = [(n, [(n, s) for s in (seeds if pool else jobs[n]['seeds'])]) for n in names or jobs]
    if pair:
        # Score two complementary mixtures separately and average scores, so every
        # forecast has one member per seed and both configurations use every seed.
        for parity in (0, 1):
            groups.append(('+'.join(names), [(names[(i + parity) % 2], s) for i, s in enumerate(seeds)]))
    rows = []
    for c, signal in enumerate(problem.targets):
        if problem.target_units[c] != 'count':
            continue
        history = None if panel is None else archived_groups(panel, problem, c)
        support, labels, empty, unseen = {}, {}, {}, {}
        for name, members_by_seed in groups:
            runs = []
            for candidate, seed in members_by_seed:
                run, _, done = seed_state(root, jobs[candidate]['scenario'], seed)
                if not done:
                    raise ValueError(f'Incomplete {candidate} seed {seed}')
                runs.append(run)
            for season, draw in product(problem.folds, range(problem.evaluation_draws)):
                members = []
                for run in runs:
                    original = run / f'eval_{season}'
                    folder = archived_fold(root, run, season, outage) if archived or outage else original
                    if draw:
                        folder = folder / f'draw-{draw}'
                    path = folder / 'corrected/forecasts.npz'
                    q, y, gap = tasks(path, problem, season, support, signal)
                    if experiment == 'rp11-joint-outage':
                        # Archive status stays fixed across replays. Actual input status can change.
                        args = problem.target_hubs[c], signal, support[season]
                        absent = empty_history(original / 'forecasts.npz', *args, exclude_fills=True)
                        hidden = empty_history(path, *args, exclude_fills=False)
                        if not np.array_equal(absent, empty.setdefault(season, absent)):
                            raise ValueError(f'Different archive support for {signal} in {path}')
                        if not np.array_equal(hidden, unseen.setdefault(season, hidden)):
                            raise ValueError(f'Different input support for {signal} in {path}')
                    members.append(q)
                if history is not None and season not in labels:
                    labels[season] = aligned_groups(history, support[season])
                for q in [mixture(members)] if pool else members:
                    data = scored(q.T, y, 'log')[['wis', 'covered_50', 'covered_90']]
                    data['above_95'] = (y > q[list(LEVELS).index(.95)]).astype(float)
                    data['below_05'] = (y < q[list(LEVELS).index(.05)]).astype(float)
                    subsets = {'all': np.ones(len(y), bool), 'retrospective_peak': abs(gap) <= 14}
                    if season in empty:
                        data['zero_q99'] = (q[list(LEVELS).index(.99)] == 0).astype(float)
                        subsets['empty_archive'] = empty[season]
                        subsets['nonempty_archive'] = ~empty[season]
                        subsets['no_admission_input'] = unseen[season]
                        subsets['has_admission_input'] = ~unseen[season]
                    if season in labels:
                        subsets['complete'] = labels[season] != 'missing'
                        subsets.update({g: labels[season] == g for g in ['rising', 'stable', 'falling', 'missing']})
                    for group, mask in subsets.items():
                        if mask.any():
                            rows.append(dict(signal=signal, season=season, name=name, group=group,
                                             tasks=mask.sum(), **data[mask].mean().to_dict()))
    table = pd.DataFrame(rows).groupby(['signal', 'season', 'name', 'group', 'tasks']).mean()
    table['evaluation_inputs'] = ('prescribed' if simulated else 'no_admissions_no_fills' if outage
                                  else 'archived_no_fills' if archived else 'archived_with_fills')
    table['report_draws'] = problem.evaluation_draws
    if pool:
        table['mixture_seeds'] = len(seeds)
    print(table.to_csv(float_format='%.5f'), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('names', nargs='*')
    parser.add_argument('--mixture', action='store_true')
    parser.add_argument('--pair', action='store_true',
                        help='Compare two full seed mixtures and a same-size half-and-half mixture')
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--archived', action='store_true', help='Use saved forecasts replayed without archive fills')
    replay.add_argument('--outage', action='store_true', help='Use replay without admissions or archive fills')
    args = parser.parse_intermixed_args()
    main(args.experiment, *args.names, pool=args.mixture, archived=args.archived, pair=args.pair, outage=args.outage)

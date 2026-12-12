"""Check admission intervals conditional on reports visible at the forecast deadline.

Run on a completed main study, optionally naming specific configurations. The
forecast inputs can contain gap fills, but the grouping variable never does.
Use --mixture to combine forecasts across all seeds before scoring each model.
"""
import argparse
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


def main(experiment, *names, pool=False, archived=False):
    root = Path('data/experiments') / experiment
    config = json.loads((root / 'experiment.json').read_text())
    problem = Problem.load(root / 'problem.json')
    if problem.evaluation_inputs != 'reported' or sha256(config['dataset']) != config['dataset_sha256']:
        raise ValueError('Expected original panel and historical reported inputs')
    panel = load(config['dataset'])
    jobs = {job['name']: job for job in read_jobs(root)}
    seeds = json.loads((root / 'study.json').read_text())['seeds']
    if pool and (len(set(seeds)) != len(seeds) or any(set(jobs[n]['seeds']) != set(seeds) for n in names or jobs)):
        raise ValueError('Use the same distinct seeds in every mixture')
    rows = []
    for c, signal in enumerate(problem.targets):
        if problem.target_units[c] != 'count':
            continue
        history = archived_groups(panel, problem, c)
        support, labels = {}, {}
        for name in names or jobs:
            job = jobs[name]
            runs = []
            for seed in seeds if pool else job['seeds']:
                run, _, done = seed_state(root, job['scenario'], seed)
                if not done:
                    raise ValueError(f'Incomplete {name} seed {seed}')
                runs.append(run)
            for season in problem.folds:
                members = []
                for run in runs:
                    folder = archived_fold(root, run, season) if archived else run / f'eval_{season}'
                    path = folder / 'corrected/forecasts.npz'
                    q, y, gap = tasks(path, problem, season, support, signal)
                    members.append(q)
                if season not in labels:
                    labels[season] = aligned_groups(history, support[season])
                for q in [mixture(members)] if pool else members:
                    data = scored(q.T, y, 'log')[['wis', 'covered_50', 'covered_90']]
                    data['above_95'] = (y > q[list(LEVELS).index(.95)]).astype(float)
                    data['below_05'] = (y < q[list(LEVELS).index(.05)]).astype(float)
                    subsets = {'all': np.ones(len(y), bool), 'complete': labels[season] != 'missing',
                               'retrospective_peak': abs(gap) <= 14}
                    subsets.update({g: labels[season] == g for g in ['rising', 'stable', 'falling', 'missing']})
                    for group, mask in subsets.items():
                        if mask.any():
                            rows.append(dict(signal=signal, season=season, name=name, group=group,
                                             tasks=mask.sum(), **data[mask].mean().to_dict()))
    table = pd.DataFrame(rows).groupby(['signal', 'season', 'name', 'group', 'tasks']).mean()
    table['evaluation_inputs'] = 'archived_no_fills' if archived else 'archived_with_fills'
    if pool:
        table['mixture_seeds'] = len(seeds)
    print(table.to_csv(float_format='%.5f'), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('names', nargs='*')
    parser.add_argument('--mixture', action='store_true')
    parser.add_argument('--archived', action='store_true', help='Use saved forecasts replayed without archive fills')
    args = parser.parse_intermixed_args()
    main(args.experiment, *args.names, pool=args.mixture, archived=args.archived)

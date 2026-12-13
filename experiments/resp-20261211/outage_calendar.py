"""Compare the full admission outage on the same autumn tasks a year apart."""
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import empty_history
from summarize import Problem, archived_fold, mixture, read_jobs, scored, seed_state, tasks


def matched_tasks(support, absent):
    # Follow each state, issuance and lead with no archived admission history
    # in autumn 2024 forward 52 weeks. Both seasons use the full outage replay.
    previous, current = support['2024-2025'], support['2025-2026']
    def keys(data):
        locs, ref, horizon, loc, *_ = data
        return pd.MultiIndex.from_arrays([locs[loc], ref, horizon])
    old, new = keys(previous), keys(current)
    if not old.is_unique or not new.is_unique:
        raise ValueError('Duplicate forecast task')
    dates = previous[1][absent]
    if len(np.unique(dates)) != 7 or not np.all((dates >= np.datetime64('2024-10-01')) &
                                               (dates < np.datetime64('2024-12-01'))):
        raise ValueError('Expected seven autumn issuances')
    indices = new.get_indexer(pd.MultiIndex.from_arrays(
        [previous[0][previous[3][absent]], dates + 364, previous[2][absent]]))
    if (indices < 0).any():
        raise ValueError('Missing forecast a year later')
    mask = np.zeros(len(new), dtype=bool)
    mask[indices] = True
    return {'2024-2025': absent, '2025-2026': mask}


def main():
    root = Path('data/experiments/rp11-joint-outage')
    problem = Problem.load(root / 'problem.json')
    rows = []
    for i, signal in enumerate(problem.targets):
        if problem.target_units[i] != 'count':
            continue
        support, groups = {}, None
        for job in read_jobs(root):
            if sorted(job['seeds']) != list(range(240, 248)):
                raise ValueError('Expected eight matched training seeds')
            draws = {season: [] for season in problem.folds}
            for seed in job['seeds']:
                run, _, done = seed_state(root, job['scenario'], seed)
                if not done:
                    raise ValueError(f'Incomplete {run}')
                for season in problem.folds:
                    folder = archived_fold(root, run, season, outage=True)
                    path = folder / 'corrected/forecasts.npz'
                    q, _, _ = tasks(path, problem, season, support, signal)
                    draws[season].append(q)
                absent = empty_history(run / 'eval_2024-2025/forecasts.npz', problem.target_hubs[i],
                                       signal, support['2024-2025'], exclude_fills=True)
                if groups is None:
                    groups = matched_tasks(support, absent)
                elif not np.array_equal(groups['2024-2025'], absent):
                    raise ValueError('Archive gaps differ across fits')
            for season, mask in groups.items():
                y = support[season][4]
                data = scored(mixture(draws[season]).T, y, 'log')
                for group, take in [('matched_autumn', mask), ('other_dates_and_leads', ~mask)]:
                    rows.append(dict(signal=signal, season=season, name=job['name'], group=group,
                                     tasks=take.sum(), wis=data.wis[take].mean(),
                                     covered_90=data.covered_90[take].mean(), mixture_seeds=len(job['seeds'])))
    print(pd.DataFrame(rows).to_csv(index=False, float_format='%.6f'), end='')


if __name__ == '__main__':
    main()

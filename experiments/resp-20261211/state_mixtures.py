"""Compare COVID admission mixtures from the recurrent network, keeping calendar and pooling effects separate."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_summary import peak_dates
from summarize import LEVELS, STATE_NAMES, Problem, Scenario, archived_fold, mixture, read_jobs, scored, seed_state


def collect(repeat, archived):
    studies = ['joint-state-repeat'] if repeat else ['joint-adapt', 'joint-season']
    seeds = list(range(264, 280) if repeat else range(152, 160))
    support, rows = {}, []
    for study in studies:
        root = Path('data/experiments') / ('rp11-' + study)
        problem = Problem.load(root / 'problem.json')
        peaks = peak_dates(root, problem)
        identity = problem.hash, json.loads((root / 'experiment.json').read_text())['dataset_sha256']
        assert identity == support.setdefault('panel', identity)
        target = 'nhsn_covid_admissions'
        c = problem.targets.index(target)
        for job in read_jobs(root):
            name = job['name']
            arm = name.split('.')[-1]
            if not name.startswith('covid-T') or arm not in ('shared', 'independent', 'separate-heads'):
                continue
            recipe = Scenario.from_string(job['scenario'])
            assert sorted(job['seeds']) == seeds and recipe.forecast_view == 'corrected'
            runs = [seed_state(root, job['scenario'], seed) for seed in seeds]
            if not all(done for _, _, done in runs):
                raise ValueError(f'Incomplete {name}')
            for season in problem.folds:
                members = []
                for run, _, _ in runs:
                    folder = archived_fold(root, run, season) if archived else run / f'eval_{season}'
                    with np.load(folder / 'corrected/forecasts.npz') as f:
                        assert list(f['target_names'])[c] == target and np.array_equal(f['quantile_levels'], LEVELS)
                        dates = f['target_dates'].astype('datetime64[D]')
                        ref = f['context_end'].astype('datetime64[D]') + 7
                        assert np.array_equal(dates, ref[:, None] + 7 * np.arange(4))
                        locs = f['locations'].astype(str)
                        valid = f['mask'][:, :, c].astype(bool)
                        valid &= (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season)[..., None]
                        valid &= np.isin(locs, list(STATE_NAMES))
                        truth = f['truth'][:, :, c][valid]
                        keys = dates, locs, valid, truth
                        assert all(np.array_equal(a, b) for a, b in zip(keys, support.setdefault(season, keys)))
                        members.append(f['quantiles'][:, :, :, c][:, valid])
                scores = scored(mixture(members).T, truth, 'log')
                maximum = np.array([peaks[season, target][loc] for loc in locs])
                near = abs((dates[..., None] - maximum).astype(int))[valid] <= 14
                month = ref[np.nonzero(valid)[0]].astype('datetime64[M]').astype(int) % 12 + 1
                for window, use in [('Oct–May', (month >= 10) | (month <= 5)),
                                    ('Dec–May', (month == 12) | (month <= 5)),
                                    ('All', month > 0), ('Jun–Sep', (month >= 6) & (month < 10))]:
                    rows.append(dict(season=season, window=window, network=arm, members=len(seeds),
                                     shifted_days=recipe.calendar_jitter, season_coordinates=recipe.season_code,
                                     archive_fills=not archived, tasks=use.sum(), peak_tasks=(near & use).sum(),
                                     wis=scores.wis[use].mean(), peak_wis=scores.wis[near & use].mean(),
                                     coverage90=scores.covered_90[use].mean(),
                                     peak_coverage90=scores.covered_90[near & use].mean()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--archived', action='store_true')
    args = parser.parse_args()
    print(collect(args.repeat, args.archived).to_csv(index=False, float_format='%.6f'), end='')

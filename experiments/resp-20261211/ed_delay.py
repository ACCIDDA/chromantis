"""Measure the effect of withholding just the latest ED week on identical admission tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import Problem, archived_fold, mixture, read_jobs, scored, seed_state, tasks


def release(path, hub, disease, support):
    locs, ref, _, loc, *_ = support
    with np.load(path) as raw:
        dates = raw['context_end'].astype('datetime64[D]') + 7
        rows = np.searchsorted(dates, ref)
        if not (np.array_equal(dates[rows], ref) and np.array_equal(raw['locations'].astype(str), locs)):
            raise ValueError('Unmatched task dates or locations')
        names = raw['input_names'].astype(str)
        seen = raw[f'available_{hub}'][:, -1]
        local = seen[rows, list(names).index(f'nssp_{disease}_proportion'), loc]
        anywhere = seen[:, np.char.startswith(names, 'nssp_')].any((1, 2))[rows]
        return local, anywhere


def main(experiment):
    root = Path('data/experiments') / experiment
    problem = Problem.load(root / 'problem.json')
    jobs = {j['name']: j for j in read_jobs(root)}
    seeds = sorted(next(iter(jobs.values()))['seeds'])
    if len(set(seeds)) != 8 or len(seeds) != 8 or any(sorted(j['seeds']) != seeds for j in jobs.values()):
        raise ValueError('Expected eight matched seeds')
    rows = []
    for signal, hub in zip(problem.targets, problem.target_hubs):
        if not signal.endswith('_admissions'):
            continue
        disease = signal.split('_')[1]
        support, visible = {}, {}
        for season in problem.folds:
            for name in jobs:
                if '.usual.' in name:
                    masked = name.replace('.usual.', '.delay.')
                elif '-usual.' in name:
                    masked = name.replace('-usual.', '-ed.')
                elif '-hospital.' in name:
                    masked = name.replace('-hospital.', '-both.')
                else:
                    continue
                results = {}
                # Independent CPU replays can round forecasts on opposite sides
                # of a half count. Measure differences where no input changed.
                checked = changed = 0
                largest = 0.
                for model in (name, masked):
                    draws = [[], []]
                    for seed in seeds:
                        run, _, done = seed_state(root, jobs[model]['scenario'], seed)
                        if not done:
                            raise ValueError(f'Incomplete {model} seed {seed}')
                        for delayed in (False, True):
                            fold = archived_fold(root, run, season, ed_delay=delayed)
                            q, y, gap = tasks(fold / 'corrected/forecasts.npz', problem, season, support, signal)
                            draws[delayed].append(q)
                            if not delayed:
                                flags = release(fold / 'forecasts.npz', hub, disease, support[season])
                                local, anywhere = visible.setdefault(season, flags)
                                if not np.array_equal(flags, (local, anywhere)):
                                    raise ValueError('Different ED availability across recipes')
                        delta = np.abs(draws[0][-1][:, ~anywhere] - draws[1][-1][:, ~anywhere])
                        checked += delta.size
                        changed += np.count_nonzero(delta)
                        largest = max(largest, delta.max(initial=0))
                    for delayed, members in enumerate(draws):
                        single = np.stack([scored(q.T, y, 'log').wis.to_numpy() for q in members])
                        mix = scored(mixture(members).T, y, 'log')
                        results[model, delayed] = single, mix
                for group, take in [('visible', local), ('visible_peak', local & (abs(gap) <= 14)),
                                    ('all', np.ones_like(local)), ('peak', abs(gap) <= 14)]:
                    if not take.any():
                        continue
                    row = dict(disease=disease, season=season, training=name, plus_ed_mask=masked,
                               group=group, tasks=take.sum(), unchanged_tasks=(take & ~anywhere).sum(),
                               season_check_quantiles=checked, season_changed_quantiles=changed,
                               season_max_abs_change=largest)
                    changes = []
                    for model, arm in [(name, 'original'), (masked, 'masked')]:
                        before, after = [results[model, d][0][:, take].mean(1) for d in (0, 1)]
                        changes.append(after - before)
                        for d, view in [(0, 'observed'), (1, 'delayed')]:
                            table = results[model, d][1].loc[take]
                            row[f'{arm}_{view}_wis'] = table.wis.mean()
                            row[f'{arm}_{view}_coverage90'] = table.covered_90.mean()
                    contrast = changes[1] - changes[0]
                    row.update(seed_delay_difference=contrast.mean(),
                               twice_seed_se=2 * contrast.std(ddof=1) / np.sqrt(len(seeds)))
                    rows.append(row)
    print(pd.DataFrame(rows).to_csv(index=False, float_format='%.7f'), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=['rp11-log-paths', 'rp11-joint-delay'])
    main(parser.parse_args().experiment)

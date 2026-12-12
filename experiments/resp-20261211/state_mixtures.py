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


def plot_screen(table):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.23, right=.975, top=.73, bottom=.31, wspace=.10)
    navy, grey = '#15364c', '#435c70'
    fig.text(.04, .923, 'Does a national summary help forecast COVID admission counts?',
             color=navy, weight='bold', size=19)
    fig.text(.04, .864, 'October–May forecasts for states and DC, horizons 0–3 weeks. Lower weighted interval scores for log(1 + admissions) are better.',
             color=grey, size=11)
    setup = [(0, 0, 'Exact training dates', '#6b7984'), (35, 0, 'Training dates shifted up to 35 days', '#b45221'),
             (35, 4, 'Same shifts plus a four-number summary', '#007668')]
    arms = ['independent', 'separate-heads', 'shared']
    for ax, (season, data) in zip(axes, table[table.window == 'Oct–May'].groupby('season')):
        ax.set_title(season[:4] + '–' + season[-2:], size=13, weight='bold', color=navy, pad=9)
        data = data.set_index(['shifted_days', 'season_coordinates', 'network'])
        for i, (days, size, title, color) in enumerate(setup):
            y = np.array([2, 1, 0]) + .225 * (1 - i)
            values = [data.loc[(days, size, arm), 'wis'] for arm in arms]
            ax.scatter(values, y, color=color, s=56, label=title, zorder=3)
            for x, pos in zip(values, y):
                ax.text(x + .003, pos, f'{x:.3f}', va='center', color=color, size=10)
        ax.set_xlim(.195, .31)
        ax.set_ylim(-.46, 2.46)
        ax.set_yticks([2, 1, 0], ['Independent networks', 'Shared encoder,\ndisease-specific outputs', 'Fully shared network'])
        ax.tick_params(length=0, pad=8, colors=grey)
        ax.grid(axis='x', color='#e6edf1')
        for pos in [.5, 1.5]:
            ax.axhline(pos, color='#d5dfe5', lw=.8)
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(.03, .81),
               ncols=3, frameon=False, handletextpad=.3, fontsize=10.5)
    notes = [
        'Each point combines eight recurrent networks. Each held-out season was evaluated on tree-adjusted Wednesday archives with gaps filled from later data.',
        'Models trained on the other three seasons of 2022–26. Training used simulated reporting errors on 25% of histories and finalized labels for the last four and next four weeks.',
        'Every model saw flu, COVID and RSV admissions and emergency visit shares. The summary pooled local history features across states and DC at each forecast date.',
        'The 2024–25 evaluation includes later training data. These two retrospective seasons cannot establish generalization to a new season.',
    ]
    for i, note in enumerate(notes):
        fig.text(.04, .195 - i * .042, note, color=grey, size=9.6)
    output = Path('output/resp-20261211')
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'covid-season.png', dpi=155, bbox_inches='tight', pad_inches=.25)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--archived', action='store_true')
    parser.add_argument('--plot', action='store_true', help='Plot the original eight-seed screen')
    args = parser.parse_args()
    if args.plot and (args.repeat or args.archived):
        parser.error('The screening plot requires the original models and gap-filled inputs')
    table = collect(args.repeat, args.archived)
    if args.plot:
        plot_screen(table)
    print(table.to_csv(index=False, float_format='%.6f'), end='')

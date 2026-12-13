"""Compare equal-size mixtures for the three diseases, season summaries and spatial context."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_summary import DISEASES, has_history, peak_dates
from summarize import LEVELS, STATE_NAMES, Problem, Scenario, archived_fold, mixture, read_jobs, scored, seed_state


def collect(repeat, archived, rsv=False, raw=False, independent=None, disease=None):
    if independent:
        studies = [independent.removeprefix('rp11-')]
        path = Path('data/experiments') / independent / 'study.json'
        seeds = sorted(json.loads(path.read_text())['seeds'])
        target = f'nhsn_{disease}_admissions'
    elif rsv:
        studies = ['joint-rsv-repeat'] if repeat else ['joint-slow', 'joint-adapt', 'joint-fast']
        seeds = list(range(280, 296) if repeat else range(152, 160))
        target = 'nhsn_rsv_admissions'
    else:
        studies = ['joint-state-repeat'] if repeat else ['joint-adapt', 'joint-season']
        seeds = list(range(264, 280) if repeat else range(152, 160))
        target = 'nhsn_covid_admissions'
    support, rows = {}, []
    for study in studies:
        root = Path('data/experiments') / ('rp11-' + study)
        problem = Problem.load(root / 'problem.json')
        peaks = peak_dates(root, problem)
        identity = problem.hash, json.loads((root / 'experiment.json').read_text())['dataset_sha256']
        assert identity == support.setdefault('panel', identity)
        c = problem.targets.index(target)
        for job in read_jobs(root):
            name = job['name']
            arm = name.split('.')[-1]
            if independent:
                if Scenario.from_string(job['scenario']).fit_partition != 'pathogen':
                    continue
            elif rsv:
                if arm not in ('shared', 'independent') or name.startswith('covid-T'):
                    continue
            elif not name.startswith('covid-T') or arm not in ('shared', 'independent', 'separate-heads'):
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
                    with np.load(folder / ('' if raw else 'corrected') / 'forecasts.npz') as f:
                        assert list(f['target_names'])[c] == target and np.array_equal(f['quantile_levels'], LEVELS)
                        dates = f['target_dates'].astype('datetime64[D]')
                        ref = f['context_end'].astype('datetime64[D]') + 7
                        assert np.array_equal(dates, ref[:, None] + 7 * np.arange(4))
                        locs = f['locations'].astype(str)
                        valid = f['mask'][:, :, c].astype(bool)
                        valid &= (problem.fold_labels(dates.ravel()).reshape(dates.shape) == season)[..., None]
                        valid &= np.isin(locs, list(STATE_NAMES))
                        truth = f['truth'][:, :, c][valid]
                        history = np.broadcast_to(has_history(f, problem, target), valid.shape)[valid]
                        keys = dates, locs, valid, truth, history
                        assert all(np.array_equal(a, b) for a, b in zip(keys, support.setdefault(season, keys)))
                        members.append(f['quantiles'][:, :, :, c][:, valid])
                scores = scored(mixture(members).T, truth, 'log')
                maximum = np.array([peaks[season, target][loc] for loc in locs])
                near = abs((dates[..., None] - maximum).astype(int))[valid] <= 14
                month = ref[np.nonzero(valid)[0]].astype('datetime64[M]').astype(int) % 12 + 1
                assert np.isfinite(scores.wis).all()
                windows = [('Oct–May', (month >= 10) | (month <= 5)),
                           ('Oct–May with admission history', ((month >= 10) | (month <= 5)) & history),
                           ('Dec–May', (month == 12) | (month <= 5))]
                if target == 'nhsn_covid_admissions':
                    windows.extend([('All', month > 0), ('Jun–Sep', (month >= 6) & (month < 10))])
                if independent:
                    options = dict(encoder=recipe.encoder, spatial=recipe.spatial, decoder=recipe.decoder,
                                   newest_mask=recipe.newest_mask, lr=recipe.lr, shifted_days=recipe.calendar_jitter,
                                   season_coordinates=recipe.season_code, own_history_only=recipe.pathogen_inputs)
                elif rsv:
                    options = dict(spatial=recipe.spatial, newest_mask=recipe.newest_mask, lr=recipe.lr)
                else:
                    options = dict(shifted_days=recipe.calendar_jitter, season_coordinates=recipe.season_code)
                for window, use in windows:
                    assert use.any() and (near & use).any()
                    rows.append(dict(season=season, window=window, network=name if independent else arm,
                                     members=len(seeds), disease=target.split('_')[1], tree_adjusted=not raw, **options,
                                     archive_fills=not archived, tasks=use.sum(), peak_tasks=(near & use).sum(),
                                     wis=scores.wis[use].mean(), peak_wis=scores.wis[near & use].mean(),
                                     coverage90=scores.covered_90[use].mean(),
                                     peak_coverage90=scores.covered_90[near & use].mean()))
    return pd.DataFrame(rows)


def plot_rsv(table):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharey=True)
    fig.subplots_adjust(left=.25, right=.97, top=.78, bottom=.27, wspace=.12, hspace=.40)
    navy, grey = '#15364c', '#435c70'
    fig.text(.04, .93, 'Does sharing one network help forecast RSV admissions?',
             weight='bold', size=19, color=navy)
    fig.text(.04, .88, 'State and DC forecasts for October–May, horizons 0–3 weeks. Lower weighted interval scores for log(1 + admissions) are better.',
             color=grey, size=11)
    rows = [('neighbors', 'Neighbors, 10% mask'), ('national_broadcast', 'National, no mask')]
    keys = [(space, lr) for space, _ in rows for lr in [.00025, .0005, .001]]
    labels = [f'{title}    {lr:g}' for _, title in rows for lr in [.00025, .0005, .001]]
    for col, (season, data) in enumerate(table[table.window == 'Oct–May'].groupby('season')):
        data = data.set_index(['network', 'spatial', 'lr'])
        for ax, metric, title in zip(axes[:, col], ['wis', 'peak_wis'], ['All weeks', 'Within 14 days of the state peak']):
            ax.set_title(season[:4] + '–' + season[-2:] + '  ·  ' + title, color=navy, weight='bold', size=12)
            points = []
            for arm, name, color, marker in [('independent', 'One network per disease', '#b45221', 'o'),
                                             ('shared', 'One network for all three diseases', '#007668', 'D')]:
                values = [data.loc[(arm, space, lr), metric] for space, lr in keys]
                points.append(values)
                ax.scatter(values, range(6), label=name, marker=marker, s=52, color=color, zorder=3)
            ax.hlines(range(6), *points, lw=2, color='#a8bac4')
            ax.set_yticks(range(6), labels)
            ax.set_ylim(5.5, -.5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis='x', color='#e6edf1')
            ax.axhline(2.5, color='#d5dfe5')
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors=grey)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(.03, .835),
               frameon=False, ncols=2, fontsize=11)
    for i, note in enumerate([
        'Each point mixes eight width-256 networks predicting quantiles. Row numbers give learning rates. Each panel has its own score scale.',
        'Each model saw all six admission and emergency visit histories with simulated errors and learned finalized values for the last and next four weeks.',
        'Neighbor models hid each location’s latest week with 10% probability during training. National models used the US summary and no extra mask.',
        'Each column holds out one season from 2022–23 through 2025–26. RSV admission labels start in November 2024, leaving one training season per column.',
        'Evaluation used Wednesday archives with gaps filled from later data and tree corrections. The 2024–25 evaluation includes later training data.',
    ]):
        fig.text(.04, .185 - .037 * i, note, size=9.8, color=grey)
    output = Path('output/resp-20261211')
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'rsv-sharing.png', dpi=155, bbox_inches='tight', pad_inches=.25)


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
    parser.add_argument('--rsv', action='store_true')
    parser.add_argument('--raw', action='store_true')
    parser.add_argument('--independent', help='Compare independently fitted models from a six-target study')
    parser.add_argument('--archived', action='store_true')
    parser.add_argument('--plot', action='store_true', help='Plot the original eight-seed screen')
    args = parser.parse_args()
    if args.plot and (args.repeat or args.archived or args.raw):
        parser.error('The screening plot requires the original models and gap-filled inputs')
    if args.independent:
        if args.repeat or args.rsv or args.plot or not args.independent.startswith('rp11-joint'):
            parser.error('Use --independent rp11-joint... with optional --raw or --archived')
        table = pd.concat([collect(False, args.archived, raw=args.raw, independent=args.independent, disease=d)
                           for d in DISEASES], ignore_index=True)
    else:
        table = collect(args.repeat, args.archived, args.rsv, args.raw)
    if args.plot:
        if args.rsv:
            plot_rsv(table)
        else:
            plot_screen(table)
    print(table.to_csv(index=False, float_format='%.6f'), end='')

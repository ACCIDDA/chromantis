"""Fit the statistical growth expert on preseason archives and score matched forecast views."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
import multiprocessing
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.build import context_end, for_hub, load
from chromantis.dataset.cv import season, season_start
from chromantis.dataset.episodes import episodes
from chromantis.evaluation.ensembles import combine
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.planner import completed_runs
from chromantis.experiment.provenance import save, sha256
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

from growth import CHANNELS, MATURE_AGE, archived_revision_pairs, fit_growth, fit_reporting_correction

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'production-masked-signals-20261205'))
from manage import INPUT_HASHES, ISSUANCES, PROBLEM, assert_sha, read
from score import KEYS, QCOLS, at_tasks, input_fingerprint, mixture, official_tasks, score, summary

sys.path.insert(0, str(HERE.parent / 'production-future-signals-20261205'))
from score_future import evaluate_native, masked_episode

PAST = Path('data/processed/panel-coverage.npz')
CURRENT = Path('data/operational-20261202/processed/panel-coverage.npz')
PANEL_HASHES = {PAST: '912d8c30b368e8b4f963dee8a6fc9d3339798f302b6f1e7bac3dcd0cb7cbeb97',
                CURRENT: 'a70fbbdcb4cd97092228d6f70363a3a057d7430318964a91bd06b493a3eda4a4'}
OLD_RUNS = Path('data/experiments/flu-production-masked-signals-20261205')
ORIGINALS = Path('data/experiments/flu-production-future-signals-20261205/protocol.json')
NEURAL = Path('data/experiments/flu-growth-20261206-forward-25')
OUT = Path('output/flu-growth-20261206')
FOLDS = ('2024-2025', '2025-2026', '2026-2027')
PROTOCOL = HERE / 'growth-protocol.json'


def latest_presesason_panel(panel, cutoff, training):
    """Only observations actually visible before the season, at least 12 weeks past the event."""
    dates = panel['dates']
    w = np.flatnonzero(panel['issuance_dates'] < np.datetime64(cutoff))[-1]
    issuance = str(panel['issuance_dates'][w])
    keep = np.asarray([season(d) in training for d in dates])
    keep &= dates <= np.datetime64(context_end(issuance)) - np.timedelta64(7 * MATURE_AGE, 'D')
    targets = np.where(keep[:, None, None], panel['asof_targets'][w], np.nan).astype(np.float32)
    info = dict(archive_issuance=issuance, last_mature_week=str(dates[keep][-1]),
                mature_training_weeks=int(keep.sum()))
    return dict(panel, targets=targets), info


def evaluation_episodes(panel, problem, held, lookback, covariates):
    eps = episodes(panel, problem, CHANNELS, lookback, 'archived', covariates,
                   horizons=problem.horizons, require_labels=False)
    if held == '2026-2027':
        by_issue = {e['issuance']: e for e in eps}
        return [by_issue[issue] for issue in ISSUANCES]
    return [e for e in eps if season(e['target_dates'][0]) == held
            and date.fromisoformat(e['target_dates'][0]).month in (10,11,12,1,2,3,4,5)
            and e['available'][:, 0].any()]


@lru_cache
def fold_setup(held):
    problem = Problem.load(PROBLEM)
    training_path = CURRENT if held == '2026-2027' else PAST
    panel = for_hub(load(training_path), 'flusight')
    end = season_start(int(held[:4]))
    allowed = tuple(f'{year}-{year+1}' for year in range(2022, end.year))
    mature, training_info = latest_presesason_panel(panel, end, allowed)
    train = episodes(mature, problem, CHANNELS, 12, 'scheduled_final', horizons=problem.horizons)
    train = [e for e in train if season(e['context_dates'][-1]) in allowed]
    growth = fit_growth(train)
    corrector = fit_reporting_correction(archived_revision_pairs(panel, allowed, end), panel['locations'])
    raw = evaluation_episodes(panel, problem, held, 12, ('hosprep_flu',))
    coverage = corrector.apply(raw)
    audit = dict(permitted_seasons=allowed, cutoff=end.isoformat(), training=training_info,
                 training_episodes=len(train), residual_paths=[len(r) for r in growth.residual_paths],
                 reporting_pairs=corrector.audit, coverage_slope=corrector.coverage_slope.tolist(),
                 score_issuances=[e['issuance'] for e in raw], panel_sha256=PANEL_HASHES[training_path])
    return panel, problem, raw, coverage, growth, audit


def task_table(raw, problem):
    metadata = pd.read_csv(problem.locations, dtype=str)
    to_fips = dict(zip(metadata.abbreviation, metadata.location))
    grid = [(e['target_dates'][0], day, signal.hub_target, h, to_fips[loc], 'US' if loc == 'US' else 'states_dc')
            for e in raw for h, day in enumerate(e['target_dates'])
            for signal in problem.target_signals for loc in e['locations']]
    frame = pd.DataFrame(grid, columns=['reference_date','target_end_date','target','horizon','location','geography'])
    frame['observed'] = np.stack([np.where(e['target_available'], e['target_values'], np.nan) for e in raw]).ravel()
    frame['forecast_index'] = np.arange(len(frame))
    return frame


def score_tasks(held, raw, problem):
    frame = task_table(raw, problem)
    if held != '2026-2027':
        return frame.loc[np.isfinite(frame.observed)].reset_index(drop=True)
    actual = official_tasks(read(OLD_RUNS / 'protocol.json'))
    check = actual.merge(frame, on=KEYS, validate='one_to_one', suffixes=('_official','_coverage'))
    if len(check) != len(actual) or not np.allclose(check.observed_official, check.observed_coverage, equal_nan=True, rtol=0, atol=0):
        raise ValueError('Coverage and production archives have different official scoring tasks or outcomes')
    if not check.forecast_index_official.eq(check.forecast_index_coverage).all():
        raise ValueError('Coverage and production archive forecast-index order differ')
    return actual[actual.observed_available].reset_index(drop=True)


@lru_cache
def network_episodes(held, lookback, covariates):
    panel, problem, raw, _, _, _ = fold_setup(held)
    network = evaluation_episodes(panel, problem, held, lookback, covariates)
    if [e['issuance'] for e in raw] != [e['issuance'] for e in network]:
        raise ValueError('Growth and neural forecast issuances differ')
    for a, b in zip(raw, network):
        if (a['locations'] != b['locations'] or a['target_dates'] != b['target_dates'] or
                not np.array_equal(a['values'][-lookback:], b['values']) or
                not np.array_equal(a['available'][-lookback:], b['available'])):
            raise ValueError('Growth and neural histories differ')
    return [masked_episode(e, 'all', ()) for e in network]


def graft(history, modified):
    """Replace only the two nowcast ages, holding all other histories and masks fixed."""
    values = history['values'].copy()
    if not np.array_equal(history['available'][-2:], modified['available'][-2:]):
        raise ValueError('A nowcast changed archived support')
    values[-2:] = modified['values'][-2:]
    return dict(history, values=values)


def run_member(row):
    torch.set_num_threads(1)
    held, recipe, config, member = row
    _, problem, raw, coverage, growth, _ = fold_setup(held)
    scenario = Scenario.from_string(config)
    path, seed = Path(member['checkpoint']), member['seed']
    manifest = read(path / 'manifest.json')
    if manifest['seed'] != seed or manifest['scenario'] != config:
        raise ValueError(f'{path} does not match its frozen seed and recipe')
    for name, field in [('model.pt','model_sha256'), ('nowcaster.pkl','corrector_sha256')]:
        if field in member:
            assert_sha(path / name, member[field])
    if held != '2026-2027':
        donor = manifest['reporting_errors']['donor_season']
        if donor != '2024-2025' or manifest['dataset_sha256'] != PANEL_HASHES[PAST]:
            raise ValueError(f'{path} did not use the legal 2024–25 donor period and frozen panel')
    native_inputs = network_episodes(held, scenario.lookback, problem.covariate_names(scenario.covariate_set))
    with (path / 'nowcaster.pkl').open('rb') as f:
        trees = pickle.load(f)
    tree_inputs = trees.apply_batch(native_inputs)
    if 'corrected_inputs_sha256' in member and input_fingerprint(tree_inputs) != member['corrected_inputs_sha256']:
        raise ValueError(f'{path} failed original archived input parity')
    coverage_inputs = [graft(e, x) for e, x in zip(native_inputs, coverage)]
    tree_growth = [graft(e, x) for e, x in zip(raw, tree_inputs)]
    network = load_model(torch.load(path / 'model.pt', map_location='cpu', weights_only=False)).eval()
    if scenario.reconstruction_labels:
        network = ForecastSlice(network, problem.future_indices(scenario))
    return recipe, seed, (evaluate_native(network, tree_inputs, seed), evaluate_native(network, coverage_inputs, seed),
                         growth.quantiles(tree_growth)), np.stack([e['values'][-2:] for e in tree_inputs])


def members(held):
    if held == '2026-2027':
        previous = read(ORIGINALS)
        sources = previous['recipe_sources']
        return previous['seeds'], {
            label: [r for r, entry in sources.items() if entry['mixture'] == label] for label in ('B7','Bes')
        }, [(held, recipe, entry['scenarios']['A'], m) for recipe, entry in sources.items()
            for m in entry['baseline_members']]
    protocol = read(NEURAL / 'proposed-study.json')
    rows, _ = completed_runs(NEURAL, seeds=protocol['seeds'])
    expected = {(recipe, seed) for recipe in protocol['candidates'] for seed in protocol['seeds']}
    if {(row['name'], row['seed']) for row in rows} != expected:
        raise ValueError('Missing a frozen seed/recipe for the 2025–26 forward comparison')
    plans = [(held, row['name'], row['scenario'], dict(seed=row['seed'], checkpoint=str(
        NEURAL / row['attempt'] / f'eval_{held}'))) for row in rows]
    return protocol['seeds'], {'B7': list(r for r in protocol['candidates'] if r != 'Bes'), 'Bes':['Bes']}, plans


def blend(first, second):
    recipes = [dict(channels=[0,1], values=a[None]) for a in (first, second)]
    return np.stack([np.floor(combine(recipes, 0, 'mixture') + .5),
                     np.minimum(.25, combine(recipes, 1, 'mixture'))], axis=-2)


def revision_scores(panel, held, raw, coverage, by_family):
    """Archive age-12 outcomes are label-only. Current season returns zero matched mature pairs."""
    observed = archived_revision_pairs(panel, (held,), str(panel['issuance_dates'][-1] + np.timedelta64(1, 'D')))
    idx = {(r['issue'], r['age']): r['later'] for r in observed}
    values = {'raw': np.stack([e['values'][-2:] for e in raw]),
              'coverage': np.stack([e['values'][-2:] for e in coverage]), **by_family}
    groups = {'US': np.asarray(raw[0]['locations']) == 'US'}
    groups['states_dc'] = ~groups['US']
    empty = np.full(raw[0]['values'].shape[1:], np.nan)
    truth = np.array([[idx.get((e['issuance'], age), empty) for age in (1,0)] for e in raw])
    visible = np.stack([e['available'][-2:] for e in raw])
    keep = np.isfinite(truth) & visible
    result = []
    for model, estimate in values.items():
        err = estimate - truth
        for age, channel in np.ndindex((2,2)):
            i = 1 - age
            for geography, loc in groups.items():
                valid = keep[:, i, channel, loc]
                error = err[:, i, channel, loc][valid]
                result.append(dict(view=model, age=age, target=CHANNELS[channel], geography=geography,
                                   tasks=len(error), mae=np.abs(error).mean() if len(error) else None,
                                   bias=error.mean() if len(error) else None))
    return pd.DataFrame(result)


def phase_table(panel, tasks, problem):
    """Classify growth from the two elapsed weeks as seen in actual age-12 reports."""
    dates = {str(day): i for i, day in enumerate(panel['dates'])}
    issues = {context_end(issuance): w for w, issuance in enumerate(panel['issuance_dates'])}
    ids = list(panel['target_names'])
    points = {n: i for i, n in enumerate(panel['locations'])}
    mapping = pd.read_csv(problem.locations, dtype=str).set_index('location').abbreviation.to_dict()
    phases = []
    for r in tasks.itertuples(index=False):
        if r.target != 'wk inc flu hosp':
            phases.append('unavailable')
            continue
        origin = date.fromisoformat(r.reference_date) - timedelta(weeks=1)
        cell = points[mapping[r.location]]
        values = []
        for day in (origin - timedelta(weeks=1), origin):
            report = issues.get((day + timedelta(weeks=MATURE_AGE)).isoformat())
            values.append(np.nan if report is None else panel['asof_targets'][report, dates[day.isoformat()], cell,
                                                                              ids.index(CHANNELS[0])])
        old, new = values
        phase = ('unavailable' if not np.isfinite(values).all() or old <= 0 else
                 'rise' if new > 1.05*old else 'fall' if new < .95*old else 'flat')
        phases.append(phase)
    return tasks.assign(recent_phase=phases)


def replay(held, workers):
    panel, problem, raw, coverage, growth, audit = fold_setup(held)
    tasks = phase_table(panel, score_tasks(held, raw, problem), problem)
    growth_coverage = growth.quantiles(coverage)
    results = [
        score(tasks, at_tasks(growth.quantiles(raw), tasks), 'Growth', 'published_reports'),
        score(tasks, at_tasks(growth_coverage, tasks), 'Growth', 'coverage_correction')]
    by_family = {}
    if held == '2026-2027':
        results.append(score(tasks, tasks[QCOLS].to_numpy(), 'Actual submitted forecasts', 'submitted'))
    if held != '2024-2025':
        seeds, groups, rows = members(held)
        predictions = [{}, {}, {}]
        tree_points = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for recipe, seed, arrays, points in pool.map(run_member, rows):
                for i, array in enumerate(arrays):
                    predictions[i][recipe, 'member', seed] = array
                tree_points[recipe, seed] = points
        for family, recipes in groups.items():
            native, alternative, growth_tree = [mixture(a, recipes, 'member', seeds) for a in predictions]
            by_family[f'{family}_trees'] = np.mean([tree_points[r, s] for r in recipes for s in seeds], axis=0)
            for forecaster, col, values in (
                (family, 'original_trees', native),
                (family, 'coverage_correction', alternative),
                (f'{family}-paired Growth', 'original_trees', growth_tree),
                (f'{family} + Growth', 'original_trees', blend(native, growth_tree)),
                (f'{family} + Growth', 'coverage_correction', blend(alternative, growth_coverage))):
                results.append(score(tasks, at_tasks(values, tasks), forecaster, col))
        audit.update(network_members=len(rows), neural_seeds=seeds)
    values = pd.concat(results, ignore_index=True)
    values = values.merge(tasks[KEYS + ['recent_phase']], on=KEYS, validate='many_to_one')
    keys = ['model','condition','target','geography','scale']
    output = OUT / held
    output.mkdir(parents=True, exist_ok=True)
    pooled = summary(values, keys).assign(horizon='all')
    detailed = summary(values, keys + ['horizon'])
    pd.concat([pooled, detailed], ignore_index=True).to_csv(output/'summary.csv', index=False)
    summary(values, keys + ['reference_date','horizon']).to_csv(output/'by_issue_horizon.csv', index=False)
    summary(values[values.recent_phase.ne('unavailable')], keys + ['recent_phase','horizon']).to_csv(
        output/'by_recent_phase.csv', index=False)
    revision_scores(panel, held, raw, coverage, by_family).to_csv(output/'nowcast_error.csv', index=False)
    save(output/'audit.json', dict(**audit, outcomes=int(len(tasks)), protocol_sha256=sha256(PROTOCOL)))
    print(f'{held}: {len(tasks)} matched outcome tasks, {len(raw)} issues; wrote {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seasons', nargs='+', choices=FOLDS, required=True)
    a = p.parse_args()
    protocol = read(PROTOCOL)
    if tuple(protocol['folds']) != FOLDS:
        raise ValueError('The growth protocol changed')
    for path, expected in {**INPUT_HASHES, **PANEL_HASHES}.items():
        assert_sha(path, expected)
    for held in a.seasons:
        replay(held, a.workers)


if __name__ == '__main__':
    main()

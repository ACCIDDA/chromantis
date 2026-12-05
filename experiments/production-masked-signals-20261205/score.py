"""Replay the paired October production fits on strict archived FluSight inputs and score matched tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
from functools import lru_cache
from hashlib import sha256 as digest
from pathlib import Path
import multiprocessing
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.build import context_end, deadline, for_hub, load, utc
from chromantis.dataset.episodes import episodes
from chromantis.evaluation.ensembles import combine
from chromantis.evaluation.quantiles import LEVELS
from chromantis.evaluation.standard import KEY, QCOLS, quantile_scores
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.planner import completed_runs
from chromantis.experiment.provenance import save, sha256
from chromantis.experiment.training import evaluate
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from chromantis.production.hubs import HUBS

from manage import (EVALUATION_PANEL, INPUT_HASHES, ISSUANCES, NAME, PROBLEM, PROBLEM_HASH, RUNS,
                    SEASON, SEEDS, TRAINING_PANEL, WEIGHTS, assert_sha, read)


OUTPUT = Path('output') / NAME
KEYS = ['target', *KEY]
METRICS = ['wis', 'dispersion', 'underprediction', 'overprediction', 'ae_median',
           'covered_50', 'covered_80', 'covered_95']


@lru_cache
def archive():
    problem = Problem.load(PROBLEM)
    panel = for_hub(load(EVALUATION_PANEL), 'flusight')
    dates = list(map(str, panel['issuance_dates']))
    rows = [dates.index(day) for day in ISSUANCES]
    for key in ('issuance_dates', 'forecast_cutoff_utc', 'asof_targets', 'asof_covariates', 'asof_covariates_national'):
        panel[key] = panel[key][rows]
    expected = [utc(deadline(day, 'flusight')) for day in ISSUANCES]
    if list(map(str, panel['forecast_cutoff_utc'])) != expected:
        raise ValueError('Evaluation cutoff does not match the FluSight deadline')
    return problem, panel


@lru_cache
def archived_episodes(input_set, covariate_set, lookback):
    problem, panel = archive()
    eps = episodes(panel, problem, problem.input_names(input_set), lookback, 'archived',
                   problem.covariate_names(covariate_set), horizons=problem.horizons, require_labels=False)
    if [e['issuance'] for e in eps] != ISSUANCES:
        raise ValueError('Archived replay does not cover the frozen set of issuances')
    for e in eps:
        if e['context_dates'][-1] != context_end(e['issuance']) or e['filled'].any() or (
            'covariates_filled' in e and e['covariates_filled'].any()
        ):
            raise ValueError(f'Invalid issuance alignment or finalized fill at {e["issuance"]}')
    return eps


def input_fingerprint(eps):
    hashed = digest()
    for e in eps:
        for key in ('issuance', 'forecast_cutoff_utc', 'context_dates', 'locations', 'input_names', 'covariate_names',
                    'values', 'available', 'covariates'):
            if key in e:
                data = np.asarray(e[key])
                hashed.update(str((key, data.dtype.str, data.shape)).encode())
                hashed.update(data.tobytes())
    return hashed.hexdigest()


def replay(checkpoint, scenario, seed):
    """Same per-issuance seed, correction and marginal quantiles as production."""
    problem, _ = archive()
    raw = archived_episodes(scenario.input_set, scenario.covariate_set, scenario.lookback)
    with (checkpoint / 'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    if corrector.strength != 1. or scenario.correction_strength != 1. or scenario.forecast_view != 'corrected':
        raise ValueError(f'{checkpoint} does not use full-strength October production correction')
    without_labels = [dict(e, target_values=np.zeros_like(e['target_values']),
                           target_available=np.zeros_like(e['target_available']), Y=np.zeros_like(e['Y']))
                      for e in raw]
    corrected = corrector.apply_batch(without_labels)
    model = load_model(torch.load(checkpoint / 'model.pt', map_location='cpu', weights_only=False))
    if scenario.reconstruction_labels:
        model = ForecastSlice(model, problem.future_indices(scenario))
    forecasts = []
    with TemporaryDirectory() as temporary:
        for e in corrected:
            torch.manual_seed(seed + 1000)
            evaluate(model, [e], 512, 'cpu', Path(temporary))
            with np.load(Path(temporary) / 'forecasts.npz') as data:
                if not (np.array_equal(data['quantile_levels'], LEVELS)
                        and np.array_equal(data['locations'], e['locations'])
                        and np.array_equal(data['target_names'], problem.targets)
                        and np.array_equal(data['target_dates'], [e['target_dates']])
                        and np.array_equal(data['context_end'], [e['context_dates'][-1]])
                        and not data['mask'].any()):
                    raise ValueError(f'Unexpected replay grid or visible future labels for {e["issuance"]}')
                forecasts.append(data['quantiles'])
    values = np.concatenate(forecasts, axis=1)
    if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values, axis=0) < 0).any():
        raise ValueError(f'{checkpoint} produced invalid quantiles')
    return values, dict(raw_inputs_sha256=input_fingerprint(raw), corrected_inputs_sha256=input_fingerprint(corrected),
                        corrector_sha256=sha256(checkpoint / 'nowcaster.pkl'), corrector=corrector.record())


def run_member(row):
    torch.set_num_threads(1)
    checkpoint = RUNS / row['attempt'] / f'eval_{SEASON}'
    manifest = read(checkpoint / 'manifest.json')
    scenario = Scenario.from_string(row['scenario'])
    seed = row['seed']
    recipe, arm = row['name'].rsplit('.', 1)
    if (manifest['seed'], manifest['scenario'], manifest['dataset_sha256'], manifest['problem_sha256'],
        manifest['corrector_kind']) != (seed, scenario.scenario_string, INPUT_HASHES[TRAINING_PANEL],
                                       PROBLEM_HASH, 'synthetic_tree'):
        raise ValueError(f'Unexpected fit provenance in {checkpoint}')
    if scenario.ili_training != 'none' and manifest.get('ili_sha256') != INPUT_HASHES[scenario.ili_path]:
        raise ValueError(f'Historical ILI pretraining did not use the frozen input in {checkpoint}')
    if manifest.get('host', '').split('.')[0] != 'g1803jles01':
        raise ValueError(f'Unexpected training hardware in {checkpoint}')
    values, audit = replay(checkpoint, scenario, seed)
    training = []
    for record in manifest['records']:
        history = record['history']
        if scenario.masked_signal_weight:
            losses = np.array([r['masked_signal_loss'] for r in history])
            if not np.isfinite(losses).all() or (losses < 0).any() or not (losses > 0).any():
                raise ValueError(f'Missing or invalid masked-signal losses in {checkpoint}')
        if not scenario.masked_signal_weight and any('masked_signal_loss' in r for r in history):
            raise ValueError(f'Unmasked training unexpectedly had an auxiliary loss in {checkpoint}')
        last = history[-1]
        auxiliary = scenario.masked_signal_weight * last.get('masked_signal_loss', 0.)
        training.append(dict(model=recipe, condition=arm, seed=seed, phase=record['phase'],
                             epochs_run=len(history), selected_epoch=record['selected_epoch'],
                             last_epoch_total_loss=last['loss'], last_epoch_weighted_aux_loss=auxiliary,
                             last_epoch_forecast_loss=last['loss'] - auxiliary))
    audit.update(recipe=recipe, condition=arm, seed=seed, host=manifest['host'], slurm=manifest['slurm'],
                 checkpoint=str(checkpoint), model_sha256=sha256(checkpoint / 'model.pt'))
    print(f'Replayed {row["name"]} s{seed}', flush=True)
    return (recipe, arm, seed), values, audit, training


def official_tasks(protocol):
    """Build task indices from actual submissions and truth from the frozen December 2 panel."""
    problem, panel = archive()
    mapping = pd.read_csv(problem.locations, dtype=str).set_index('abbreviation').location.to_dict()
    reference, target, location, horizon = [], [], [], []
    truth = []
    study_targets = [signal.hub_target for signal in problem.target_signals]
    target_indices = [list(panel['target_names']).index(name) for name in problem.targets]
    all_days = list(map(str, panel['dates']))
    fips = [mapping[loc] for loc in panel['locations']]
    for issuance in ISSUANCES:
        ref = date.fromisoformat(issuance) + timedelta(days=3)
        for h in range(4):
            day = (ref + timedelta(weeks=h)).isoformat()
            reference.extend([(ref.isoformat(), day)] * (len(fips) * len(study_targets)))
            target.extend(np.repeat(study_targets, len(fips)))
            location.extend(fips * len(study_targets))
            horizon.extend([h] * (len(fips) * len(study_targets)))
            truth.extend(panel['targets'][all_days.index(day)][:, target_indices].T.ravel()
                         if day in all_days else [np.nan] * (len(fips) * len(study_targets)))
    task_index = pd.DataFrame(dict(target=target, reference_date=[r[0] for r in reference],
                                   target_end_date=[r[1] for r in reference], location=location,
                                   horizon=horizon, observed=truth, forecast_index=np.arange(len(truth))))
    submissions = []
    for path, expected in protocol['archived_submissions'].items():
        assert_sha(path, expected)
        f = pd.read_csv(path, dtype={'location': str})
        f = f[f.target.isin(study_targets) & f.output_type.eq('quantile')].copy()
        f['horizon'] = pd.to_numeric(f.horizon, errors='raise')
        if not f.horizon.isin(range(4)).all():
            raise ValueError(f'Unexpected weekly horizon in {path}')
        f['horizon'] = f.horizon.astype(int)
        f['output_type_id'] = pd.to_numeric(f.output_type_id, errors='raise')
        wide = f.pivot(index=KEYS, columns='output_type_id', values='value')
        if not np.array_equal(wide.columns, LEVELS) or wide.isna().any().any() or len(wide) != 416:
            raise ValueError(f'Incomplete archived submission tasks or quantile grid in {path}')
        wide.columns = QCOLS
        submissions.append(wide.reset_index())
    task_index = pd.concat(submissions).merge(task_index, on=KEYS, how='left', validate='one_to_one')
    if task_index.forecast_index.isna().any():
        raise ValueError('At least one actual submitted task is missing from the evaluation grid')
    task_index['geography'] = np.where(task_index.location.eq('US'), 'US', 'states_dc')
    task_index['observed_available'] = np.isfinite(task_index.observed)
    return task_index


def mixture(predictions, recipes, arm, seeds):
    parts = [dict(channels=[0, 1], values=np.stack([predictions[recipe, arm, seed] for seed in seeds]))
             for recipe in recipes]
    hosp = np.floor(combine(parts, 0, 'mixture') + .5)
    ed = np.minimum(combine(parts, 1, 'mixture'), HUBS['flusight']['maximums']['wk inc flu prop ed visits'])
    return np.stack([hosp, ed], axis=-2)


def score(tasks, quantiles, model, condition, seed=None):
    q = np.asarray(quantiles, dtype=float)
    if not np.isfinite(q).all() or (q < 0).any() or (np.diff(q, axis=1) < 0).any():
        raise ValueError(f'Invalid quantiles for {model} {condition}')
    frames = []
    for scale in ('natural', 'log1p'):
        select = np.ones(len(tasks), dtype=bool) if scale == 'natural' else tasks.target.eq('wk inc flu hosp').to_numpy()
        actual = tasks.observed.to_numpy()[select]
        values = q[select]
        if scale == 'log1p':
            actual, values = np.log1p(actual), np.log1p(values)
        metrics = quantile_scores(values, actual)
        cells = tasks.loc[select, KEYS + ['geography']].reset_index(drop=True)
        frames.append(pd.concat([cells, metrics], axis=1).assign(model=model, condition=condition, scale=scale, seed=seed))
    return pd.concat(frames, ignore_index=True)


def at_tasks(values, tasks):
    return values.reshape(len(LEVELS), -1).T[tasks.forecast_index.to_numpy(dtype=int)]


def summary(cells, keys):
    group = cells.groupby(keys, sort=True, dropna=False)
    return group[METRICS].mean().assign(n_tasks=group.size()).reset_index()


def uncertainty(cells, seed_cells, model):
    primary = lambda f: f[(f.model == model) & (f.geography == 'states_dc') & (f.scale == 'log1p')]
    by_week = primary(cells).groupby(['reference_date', 'condition']).wis.agg(['sum', 'size'])
    totals = by_week['sum'].unstack()
    sizes = by_week['size'].unstack()
    delta = (totals.masked_signal - totals.forecast_only).to_numpy()
    counts = sizes.forecast_only.to_numpy()
    if not sizes.masked_signal.equals(sizes.forecast_only) or len(counts) != 8:
        raise ValueError('Uncertainty calculation requires all eight weeks with paired tasks')
    rng = np.random.default_rng(20261205)
    consecutive = (rng.integers(0, 8, (10000, 2, 1)) + np.arange(4)) % 8
    bootstrap = delta[consecutive].sum((1, 2)) / counts[consecutive].sum((1, 2))
    paired = primary(seed_cells).groupby(['seed', 'condition']).wis.mean().unstack()
    assignment = (paired.masked_signal - paired.forecast_only).to_numpy()
    paired_bootstrap = rng.choice(assignment, (10000, len(assignment))).mean(1)
    return dict(model=model, pooled_ensemble_difference=float(delta.sum() / counts.sum()),
                four_week_issuance_block_interval=np.quantile(bootstrap, [.025, .975]).tolist(),
                mean_single_seed_difference=float(assignment.mean()),
                single_seed_difference_quantiles=np.quantile(assignment, [.025, .5, .975]).tolist(),
                paired_seed_mean_interval=np.quantile(paired_bootstrap, [.025, .975]).tolist(),
                seeds=len(assignment), weeks=len(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--preflight', action='store_true', help='Check hashes, deadline archives and submission tasks without scoring')
    parser.add_argument('--pilot-check', action='store_true', help='Check completed seed-200 paired inputs and inference without scoring')
    args = parser.parse_args()
    protocol = read(RUNS / 'protocol.json')
    if protocol['inputs'] != INPUT_HASHES or protocol['evaluation_issuances'] != ISSUANCES or protocol['seeds'] != SEEDS:
        raise ValueError('The experiment protocol does not match this replay')
    for path, expected in INPUT_HASHES.items():
        assert_sha(path, expected)
    tasks = official_tasks(protocol)
    baselines = {r: info['baseline'] for recipes in protocol['recipe_sources'].values() for r, info in recipes.items()}
    if args.preflight:
        for recipe, value in baselines.items():
            eps = archived_episodes(value['input_set'], value['covariate_set'], value['lookback'])
            print(recipe, len(eps), input_fingerprint(eps))
        print(f'Validated {len(tasks)} archived submission tasks and {tasks.observed_available.sum()} outcomes')
        return

    seeds = SEEDS[:1] if args.pilot_check else SEEDS
    runs, _ = completed_runs(RUNS, seeds=seeds)
    required = {(f'{recipe}.{arm}', seed) for recipe in baselines for arm in WEIGHTS for seed in seeds}
    if {(r['name'], r['seed']) for r in runs} != required or len(runs) != len(required):
        raise ValueError('Scoring requires every frozen recipe, condition and seed')
    for run in runs:
        recipe, arm = run['name'].rsplit('.', 1)
        if asdict(Scenario.from_string(run['scenario'])) != dict(baselines[recipe], masked_signal_weight=WEIGHTS[arm]):
            raise ValueError(f'{recipe} {arm} differs from the frozen recipe')
    predictions, audits, loss_rows = {}, {}, []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for key, values, audit, training in pool.map(run_member, runs):
            predictions[key], audits[key] = values, audit
            loss_rows.extend(training)
    for recipe in baselines:
        for seed in seeds:
            left, right = (audits[recipe, arm, seed] for arm in WEIGHTS)
            for field in ('corrector', 'raw_inputs_sha256', 'corrected_inputs_sha256', 'host'):
                if left[field] != right[field]:
                    raise ValueError(f'{recipe} s{seed}: paired {field} differs')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.pilot_check:
        save(OUTPUT / 'pilot-audit.json', dict(members=list(audits.values())))
        print('Pilot matched on all four recipes, paired correctors and archived input hashes; no WIS was computed')
        return

    groups = {model: list(recipes) for model, recipes in protocol['recipe_sources'].items()}
    groups.update({name: [name] for name in baselines if name not in groups})
    scored = tasks.loc[tasks.observed_available].reset_index(drop=True)
    all_cells = [score(scored, scored[QCOLS].to_numpy(), 'archived_submissions', 'submitted')]
    seed_cells = []
    for group, recipes in groups.items():
        for arm in WEIGHTS:
            values = mixture(predictions, recipes, arm, SEEDS)
            all_cells.append(score(scored, at_tasks(values, scored), group, arm))
            if group in ('B7', 'Bes'):
                for seed in SEEDS:
                    values = mixture(predictions, recipes, arm, [seed])
                    seed_cells.append(score(scored, at_tasks(values, scored), group, arm, seed))
    cells, per_seed = pd.concat(all_cells, ignore_index=True), pd.concat(seed_cells, ignore_index=True)
    keys = ['model', 'condition', 'target', 'geography', 'scale']
    by_horizon = summary(cells, keys + ['horizon'])
    pooled = summary(cells, keys).assign(horizon='all')
    pd.concat([pooled, by_horizon], ignore_index=True).to_csv(OUTPUT / 'summary.csv', index=False)
    summary(cells, keys + ['reference_date', 'horizon']).to_csv(OUTPUT / 'by_issue_horizon.csv', index=False)
    summary(per_seed, keys + ['seed']).to_csv(OUTPUT / 'by_seed.csv', index=False)
    pd.DataFrame(loss_rows).to_csv(OUTPUT / 'training_losses.csv', index=False)
    tasks.drop(columns=QCOLS).to_csv(OUTPUT / 'task_support.csv', index=False)
    save(OUTPUT / 'audit.json', dict(protocol_sha256=sha256(RUNS / 'protocol.json'), members=list(audits.values()),
                                     submission_tasks=len(tasks), scored_tasks=len(scored),
                                     uncertainty=[uncertainty(cells, per_seed, group) for group in ('B7', 'Bes')]))
    print(f'Wrote matched production scores to {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()

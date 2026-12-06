"""Validate the fixed future-signal study and replay the native and auxiliary forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256 as digest
from pathlib import Path
import multiprocessing
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.episodes import calendar
from chromantis.evaluation.quantiles import LEVELS
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.planner import completed_runs
from chromantis.experiment.provenance import save, sha256
from chromantis.experiment.training import evaluate
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario

from manage_future import (INPUT_HASHES, OUTPUT, PROBLEM_HASH, PROTOCOL,
                           REFERENCE_ARM, RUNS, SEASON, SEEDS, TRAIN_ARMS, TRAINING_PANEL, assert_sha, read)
from score import (QCOLS, archive, archived_episodes, at_tasks, input_fingerprint, mixture, official_tasks, score,
                   summary, uncertainty)


VIEWS = ('all', 'without_admissions', 'without_ed', 'without_added_covariates')
CONTRASTS = (('A', 'B'), ('B', 'C05'), ('B', 'C20'), ('C05', 'D05'), ('C20', 'D20'),
             ('B', 'D05'), ('B', 'D20'))
ARMS = [REFERENCE_ARM, *TRAIN_ARMS]


def masked_episode(e, view, added):
    result = dict(e, target_values=np.zeros_like(e['target_values']),
                  target_available=np.zeros_like(e['target_available']), Y=np.zeros_like(e['Y']))
    if view in ('without_admissions', 'without_ed'):
        channel = int(view == 'without_ed')
        result['values'] = e['values'].copy()
        result['available'] = e['available'].copy()
        result['values'][:, channel] = 0
        result['available'][:, channel] = False
    if view == 'without_added_covariates' and 'covariates' in e:
        indices = [i for i, name in enumerate(e['covariate_names']) if name in added]
        result['covariates'] = e['covariates'].copy()
        result['covariates'][:, indices] = 0
    return result


def target_inputs(eps):
    return input_fingerprint([{k: v for k, v in e.items() if not k.startswith('covariate')} for e in eps])


def learned_tree_fingerprint(corrector):
    """Hash fitted values rather than pickle memoization or structured-array padding."""
    hashed = digest()

    def add(value):
        array = np.asarray(value)
        if array.dtype.names:
            for name in array.dtype.names:
                hashed.update(name.encode() + b'\0')
                add(array[name])
        else:
            if array.dtype.hasobject:
                raise ValueError('Unexpected object array in numeric correction trees')
            hashed.update(repr((array.shape, array.dtype.str)).encode() + b'\0')
            hashed.update(array.tobytes())

    add(len(corrector.models))
    for model in corrector.models:
        if (getattr(model, '_preprocessor', None) is not None
                or np.any(getattr(model, 'is_categorical_', None))):
            raise ValueError('Expected the original numeric correction trees')
        add(model.n_features_in_)
        add(model._baseline_prediction)
        mapper = model._bin_mapper
        add(mapper.missing_values_bin_idx_)
        add(mapper.n_bins_non_missing_)
        for thresholds in mapper.bin_thresholds_:
            add(thresholds)
        add(len(model._predictors))
        for iteration in model._predictors:
            add(len(iteration))
            for tree in iteration:
                add(tree.nodes)
                add(tree.raw_left_cat_bitsets)
                add(tree.binned_left_cat_bitsets)
    return hashed.hexdigest()


@lru_cache
def future_covariate_truth(names, target_dates):
    _, panel = archive()
    indices = [list(panel['covariate_names']).index(name) for name in names]
    rows = {str(day): i for i, day in enumerate(panel['dates'])}
    cell = panel['covariates'][..., indices].transpose(0, 2, 1)
    unknown = np.full_like(cell[0], np.nan)
    return np.stack([cell[rows[day]] if day in rows else unknown for day in target_dates])


def auxiliary_forecast(model, episode, verify_only):
    """Predict before touching outcomes; persistence has the same visible inputs."""
    primary = model.models[0] if hasattr(model, 'models') else model
    history = torch.as_tensor(episode['values'][None])
    visible = torch.as_tensor(episode['available'][None])
    covariates = torch.as_tensor(episode['covariates'][None])
    dates = episode['context_dates']
    locations = list(episode['locations'])
    time = torch.as_tensor(calendar([dates[-1]]))
    with torch.no_grad():
        prediction = primary.future_signal_predictions(history, visible, time, locations, covariates)[0, :, 2:]
    if not torch.isfinite(prediction).all() or tuple(prediction.shape[:2]) != (4, 2):
        raise ValueError('Invalid future covariate head')
    if verify_only:
        return None
    names = primary.config['future_signal_covariates']
    truth = future_covariate_truth(tuple(names), episode['target_dates'])
    trained = primary.covariate_trained[primary.future_signal_covariate_indices].numpy()
    observed = np.isfinite(truth) & trained[None]
    cov = episode['covariates'][:, primary.future_signal_covariate_indices]
    past = np.where(cov[..., 1, :].astype(bool), cov[..., 0, :], np.nan)
    newest = np.where(np.isfinite(past), np.arange(len(past))[:, None, None], -1).max(0)
    persistence = np.take_along_axis(past, newest.clip(min=0)[None], axis=0)
    persistence = np.where(newest[None] >= 0, persistence, np.nan)
    with torch.no_grad():
        y = primary.future_signal_covariate_space(torch.as_tensor(truth)).numpy()
        p = primary.future_signal_covariate_space(torch.as_tensor(persistence)).numpy()
    return np.where(observed, np.abs(prediction.numpy() - y), np.nan), np.where(observed, np.abs(p - y), np.nan)


def evaluate_native(model, episodes, seed):
    forecasts = []
    with TemporaryDirectory() as temporary:
        for e in episodes:
            torch.manual_seed(seed + 1000)
            evaluate(model, [e], 512, 'cpu', Path(temporary))
            with np.load(Path(temporary) / 'forecasts.npz') as data:
                if not (np.array_equal(data['quantile_levels'], LEVELS)
                        and np.array_equal(data['locations'], e['locations'])
                        and np.array_equal(data['target_names'], e['target_names'])
                        and np.array_equal(data['target_dates'], [e['target_dates']])
                        and np.array_equal(data['context_end'], [e['context_dates'][-1]])
                        and not data['mask'].any()):
                    raise ValueError(f'Incorrect native grid or visible score labels at {e["issuance"]}')
                forecasts.append(data['quantiles'])
    values = np.concatenate(forecasts, axis=1)
    if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values, axis=0) < 0).any():
        raise ValueError('Invalid native quantiles')
    return values


def run_member(row):
    torch.set_num_threads(1)
    recipe, arm, seed = row['recipe'], row['arm'], row['seed']
    checkpoint = Path(row['checkpoint'])
    scenario = Scenario.from_string(row['scenario'])
    manifest = read(checkpoint / 'manifest.json')
    if (manifest['seed'], manifest['scenario'], manifest['dataset_sha256'], manifest['problem_sha256'],
        manifest['corrector_kind']) != (seed, scenario.scenario_string, INPUT_HASHES[TRAINING_PANEL],
                                       PROBLEM_HASH, 'synthetic_tree'):
        raise ValueError(f'{checkpoint} does not match the frozen fit')
    if manifest.get('host', '').split('.')[0] != 'g1803jles01':
        raise ValueError(f'{checkpoint} trained off the pinned L40 host')
    if scenario.ili_training != 'none' and manifest.get('ili_sha256') != INPUT_HASHES[scenario.ili_path]:
        raise ValueError(f'{checkpoint} used different historical ILI')
    if scenario.forecast_view != 'corrected' or scenario.correction_strength != 1:
        raise ValueError(f'{checkpoint} does not use full-strength correction')
    problem, _ = archive()
    extra = problem.covariate_names(PROTOCOL['added_covariates'])
    strict = archived_episodes(scenario.input_set, scenario.covariate_set, scenario.lookback)
    with (checkpoint / 'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    if corrector.strength != 1.:
        raise ValueError(f'{checkpoint} does not have full-strength correction trees')
    model = load_model(torch.load(checkpoint / 'model.pt', map_location='cpu', weights_only=False)).eval()
    native = ForecastSlice(model, problem.future_indices(scenario)) if scenario.reconstruction_labels else model
    views, aux, fingerprints = {}, {}, {}
    for view in VIEWS:
        histories = [masked_episode(e, view, extra) for e in strict]
        corrected = corrector.apply_batch(histories)
        if scenario.future_signal_weight:
            results = [auxiliary_forecast(model, e, row['verify_only']) for e in histories]
            if not row['verify_only']:
                aux[view] = np.stack(results)
        views[view] = evaluate_native(native, corrected, seed)
        fingerprints[view] = dict(raw=input_fingerprint(histories), corrected=input_fingerprint(corrected),
                                  corrected_targets=target_inputs(corrected))
    audit = dict(recipe=recipe, arm=arm, seed=seed, host=manifest['host'], checkpoint=str(checkpoint),
                 model_sha256=sha256(checkpoint / 'model.pt'), corrector_sha256=sha256(checkpoint / 'nowcaster.pkl'),
                 learned_trees_sha256=learned_tree_fingerprint(corrector), views=fingerprints)
    if arm == REFERENCE_ARM:
        for key in ('model_sha256', 'corrector_sha256'):
            if audit[key] != row[key]:
                raise ValueError(f'{checkpoint} differs from the pinned reused control')
        if (fingerprints['all']['raw'], fingerprints['all']['corrected']) != (
            row['raw_inputs_sha256'], row['corrected_inputs_sha256']
        ):
            raise ValueError(f'{checkpoint} did not reproduce earlier strict-archive inputs')
    training = []
    for record in manifest['records']:
        history = record['history']
        if scenario.future_signal_weight:
            loss = np.array([r['future_signal_loss'] for r in history])
            if not np.isfinite(loss).all() or (loss < 0).any() or not (loss > 0).any():
                raise ValueError(f'{checkpoint}: future-signal loss was not active in {record["phase"]}')
        elif any('future_signal_loss' in r for r in history):
            raise ValueError(f'{checkpoint}: future-signal loss appeared in its control')
        last = history[-1]
        weighted = scenario.future_signal_weight * last.get('future_signal_loss', 0.)
        training.append(dict(recipe=recipe, arm=arm, seed=seed, phase=record['phase'],
                             epochs_run=len(history), selected_epoch=record['selected_epoch'],
                             total=last['loss'], weighted_future=weighted, native=last['loss'] - weighted))
    return (recipe, arm, seed), views, aux, audit, training


def validate_pairs(audits, sources, seeds):
    for recipe in sources:
        for seed in seeds:
            a, b, *aux = [audits[recipe, arm, seed] for arm in ARMS]
            for value in (b, *aux):
                if a['learned_trees_sha256'] != value['learned_trees_sha256']:
                    raise ValueError(f'{recipe} s{seed}: learned trees differ across arms')
                if a['host'] != value['host']:
                    raise ValueError(f'{recipe} s{seed}: training host differs across arms')
                for view in VIEWS:
                    if a['views'][view]['corrected_targets'] != value['views'][view]['corrected_targets']:
                        raise ValueError(f'{recipe} s{seed}: corrected target inputs differ across arms')
            for value in aux:
                if b['corrector_sha256'] != value['corrector_sha256'] or b['views'] != value['views']:
                    raise ValueError(f'{recipe} s{seed}: neural inputs or correction trees differ among extended arms')


def member_rows(pinned, seeds, verify_only):
    rows, _ = completed_runs(RUNS, seeds=seeds)
    sources = pinned['recipe_sources']
    expected = {(r, arm, seed) for r in sources for arm in ARMS for seed in seeds}
    jobs = {}
    for row in rows:
        recipe, arm = row['name'].rsplit('.', 1)
        if row['scenario'] != sources[recipe]['scenarios'][arm]:
            raise ValueError(f'Unexpected recipe {recipe} arm {arm}')
        key = recipe, arm, row['seed']
        jobs[key] = dict(recipe=recipe, arm=arm, seed=row['seed'], scenario=row['scenario'],
                         checkpoint=str(RUNS / row['attempt'] / f'eval_{SEASON}'), verify_only=verify_only)
    for recipe, info in sources.items():
        for m in info['baseline_members']:
            if m['seed'] not in seeds:
                continue
            assert_sha(Path(m['checkpoint']) / 'manifest.json', m['manifest_sha256'])
            jobs[recipe, REFERENCE_ARM, m['seed']] = dict(m, recipe=recipe, arm=REFERENCE_ARM,
                scenario=info['scenarios'][REFERENCE_ARM], verify_only=verify_only)
    if set(jobs) != expected:
        raise ValueError('Scoring requires every frozen recipe, condition and paired seed')
    return jobs.values()


def describe_archive(sources):
    problem, _ = archive()
    result = []
    for recipe, info in sources.items():
        s = Scenario.from_string(info['scenarios']['B'])
        eps = archived_episodes(s.input_set, s.covariate_set, s.lookback)
        for e in eps:
            for name in problem.covariate_names(PROTOCOL['added_covariates']):
                observed = e['covariates'][:, e['covariate_names'].index(name), 1].astype(bool)
                ages = np.where(observed[::-1].any(0), observed[::-1].argmax(0), -1)
                result.append(dict(recipe=recipe, issuance=e['issuance'], signal=name,
                                   observed_history_cells=int(observed.sum()), locations_with_history=int((ages >= 0).sum()),
                                   min_latest_age=int(ages[ages >= 0].min()) if (ages >= 0).any() else None,
                                   median_latest_age=float(np.median(ages[ages >= 0])) if (ages >= 0).any() else None,
                                   max_latest_age=int(ages.max())))
    return pd.DataFrame(result)


def auxiliary_summary(values, sources):
    problem, panel = archive()
    names = problem.covariate_names(PROTOCOL['added_covariates'])
    national = np.asarray(panel['locations']) == 'US'
    result = []
    for recipe in sources:
        for view in VIEWS:
            arrays = {arm: np.stack([values[recipe, arm, seed][view] for seed in SEEDS])
                      for arm in ARMS if arm[:1] in ('C', 'D')}
            first = arrays['C05']
            if not all(np.array_equal(np.isfinite(a), np.isfinite(first)) for a in arrays.values()):
                raise ValueError(f'{recipe} {view}: auxiliary heads have different task support')
            # Shape [seed, issue, error type (model, persistence), horizon, signal, location].
            for arm, a in arrays.items():
                for i, signal in enumerate(names):
                    for geography, locs in (('states_dc', ~national), ('US', national)):
                        primary, persistence = a[:, :, :, :, i][..., locs].transpose(2, 0, 1, 3, 4)
                        for horizon_index in [None, *range(4)]:
                            central, last = (primary, persistence) if horizon_index is None else (
                                primary[:, :, horizon_index], persistence[:, :, horizon_index])
                            eligible = np.isfinite(central)
                            matched = eligible & np.isfinite(last)
                            result.append(dict(recipe=recipe, view=view, arm=arm, signal=signal, geography=geography,
                                               horizon='all' if horizon_index is None else horizon_index,
                                               n_tasks=int(eligible[0].sum()), n_persistence_tasks=int(matched[0].sum()),
                                               mae=float(central[eligible].mean()) if eligible.any() else None,
                                               mae_on_persistence_tasks=float(central[matched].mean()) if matched.any() else None,
                                               persistence_mae=float(last[matched].mean()) if matched.any() else None))
    return pd.DataFrame(result)


def report(predictions, auxiliary, tasks, audits, training, pinned):
    sources = pinned['recipe_sources']
    groups = {label: [r for r, s in sources.items() if s['mixture'] == label] for label in ('B7', 'Bes')}
    groups.update({r: [r] for r in sources if r not in groups})
    scored = tasks.loc[tasks.observed_available].reset_index(drop=True)
    official = score(scored, scored[QCOLS].to_numpy(), 'archived_submissions', 'submitted').assign(view='all')
    cells, primary_seeds = [official], []
    for view in VIEWS:
        members = {key: values.pop(view) for key, values in predictions.items()}
        for group, recipes in groups.items():
            for arm in ARMS:
                q = mixture(members, recipes, arm, SEEDS)
                cells.append(score(scored, at_tasks(q, scored), group, arm).assign(view=view))
                if view == 'all' and group in ('B7', 'Bes'):
                    primary = scored[(scored.target == 'wk inc flu hosp') & (scored.geography == 'states_dc')]
                    for seed in SEEDS:
                        q = mixture(members, recipes, arm, [seed])
                        seed_scores = score(primary, at_tasks(q, primary), group, arm, seed)
                        primary_seeds.append(seed_scores[seed_scores.scale == 'log1p'])
        del members
    cells = pd.concat(cells, ignore_index=True)
    per_seed = pd.concat(primary_seeds, ignore_index=True)
    keys = ['model', 'condition', 'view', 'target', 'geography', 'scale']
    pooled = summary(cells, keys).assign(horizon='all')
    pd.concat([pooled, summary(cells, keys + ['horizon'])], ignore_index=True).to_csv(OUTPUT / 'summary.csv', index=False)
    summary(cells, keys + ['reference_date', 'horizon']).to_csv(OUTPUT / 'by_issue_horizon.csv', index=False)
    summary(per_seed, ['model', 'condition', 'seed']).to_csv(OUTPUT / 'paired_seed_scores.csv', index=False)
    pd.DataFrame(training).to_csv(OUTPUT / 'training_losses.csv', index=False)
    tasks.drop(columns=QCOLS).to_csv(OUTPUT / 'task_support.csv', index=False)
    auxiliary_summary(auxiliary, sources).to_csv(OUTPUT / 'auxiliary_covariate_mae.csv', index=False)
    contrasts = []
    only = cells[cells.view == 'all']
    for group in ('B7', 'Bes'):
        for initial, treatment in CONTRASTS:
            rename = {initial: 'forecast_only', treatment: 'masked_signal'}
            pair = only[only.condition.isin(rename)].assign(condition=lambda f: f.condition.map(rename))
            seeds = per_seed[per_seed.condition.isin(rename)].assign(condition=lambda f: f.condition.map(rename))
            contrasts.append(dict(initial=initial, treatment=treatment, **uncertainty(pair, seeds, group)))
    save(OUTPUT / 'audit.json', dict(protocol_sha256=sha256(RUNS / 'protocol.json'),
                                     members=list(audits.values()), contrasts=contrasts,
                                     submission_tasks=len(tasks), scored_tasks=len(scored)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--pilot-check', action='store_true')
    args = parser.parse_args()
    pinned = read(RUNS / 'protocol.json')
    if pinned['protocol'] != PROTOCOL or pinned['inputs'] != INPUT_HASHES or pinned['seeds'] != SEEDS:
        raise ValueError('Frozen protocol differs from this scorer')
    for path, expected in INPUT_HASHES.items():
        assert_sha(path, expected)
    tasks = official_tasks(pinned)
    sources = pinned['recipe_sources']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    describe_archive(sources).to_csv(OUTPUT / 'archived_covariate_support.csv', index=False)
    if args.preflight:
        print(f'Validated pinned archive and {len(tasks)} submission tasks. No forecasts scored.')
        return

    seeds = SEEDS[:1] if args.pilot_check else SEEDS
    jobs = member_rows(pinned, seeds, args.pilot_check)
    predictions, auxiliary, audits, training = {}, {}, {}, []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for key, views, aux, audit, rows in pool.map(run_member, jobs):
            predictions[key], auxiliary[key], audits[key] = views, aux, audit
            training.extend(rows)
            print(f'Replayed {key}', flush=True)
    validate_pairs(audits, sources, seeds)
    if args.pilot_check:
        save(OUTPUT / 'pilot-audit.json', dict(members=list(audits.values()), scores_computed=False))
        print('All four recipes passed paired tree, strict replay and finite auxiliary prediction checks; no scores computed')
        return
    report(predictions, auxiliary, tasks, audits, training, pinned)
    print(f'Completed matched future-signal study scores in {OUTPUT}')


if __name__ == '__main__':
    main()

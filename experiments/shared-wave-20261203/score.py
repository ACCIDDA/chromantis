"""Matched archive-input diagnostics; run on a CPU Slurm allocation.

Forecasts are scored where individual target weeks are observed. In a partial
season the ordinary scores use the latest snapshot labels, which may be revised.
The separate 12-week subset uses those labels only once their reference weeks
have reached the nominal mature-report deadline (12 weeks and four days later).
The optional ridge benchmark learns admission log growth on the baseline's
cross-corrected artificial histories with leave-one-training-season-out residuals.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chromantis.dataset import cv
from chromantis.dataset.build import load
from chromantis.dataset.reporting_error import ReportingErrors
from chromantis.evaluation.quantiles import LEVELS
from chromantis.evaluation.standard import scored
from chromantis.experiment.fit import cross_correct, real_pairs
from chromantis.experiment.planner import ranking_runs, read_jobs
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem


def growth_features(eps):
    """Two one-week log changes per signal, validity flags, and admission anchor."""
    x = np.stack([e['values'][-3:] for e in eps]).astype(float)
    mask = np.stack([e['available'][-3:] for e in eps]).astype(bool)
    logs = np.empty_like(x)
    logs[:, :, 0] = np.log1p(np.maximum(0, x[:, :, 0]))
    ed = np.clip(x[:, :, 1], .0001, .9999)
    logs[:, :, 1] = np.log(ed / (1-ed))
    valid = mask[:, 1:] & mask[:, :-1]
    changes = np.where(valid, np.diff(logs, axis=1), 0)
    features = np.concatenate([changes.reshape(len(eps), 4, -1), valid.reshape(len(eps), 4, -1)], axis=1).transpose(0, 2, 1)
    values = np.stack([e['values'][:, 0] for e in eps])
    available = np.stack([e['available'][:, 0] for e in eps])
    last = (available * np.arange(1, values.shape[1]+1)[None, :, None]).argmax(1)
    anchor = np.take_along_axis(values, last[:, None], axis=1)[:, 0]
    anchor = np.where(available.any(1), anchor, 1.)
    return features, np.log1p(np.maximum(0, anchor)), changes, valid


def ridge_paths(train, evaluate, seed=44):
    features, anchor, _, _ = growth_features(train)
    future_x, future_anchor, _, _ = growth_features(evaluate)
    y = np.stack([e['target_values'][:, 0] for e in train])
    mask = np.stack([e['target_available'][:, 0] for e in train]).astype(bool)
    target = np.log1p(y) - anchor[:, None]
    seasons = np.array([cv.season(e['context_dates'][-1]) for e in train])
    residual = np.full_like(target, np.nan, dtype=float)
    means = np.zeros((len(evaluate), 4, y.shape[-1]))
    x = features.reshape(-1, features.shape[-1])
    for h in range(4):
        fit_mask = mask[:, h].reshape(-1)
        response = target[:, h].reshape(-1)
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(x[fit_mask], response[fit_mask])
        means[:, h] = model.predict(future_x.reshape(-1, x.shape[-1])).reshape(len(evaluate), -1)
        for season in np.unique(seasons):
            held = np.broadcast_to((seasons == season)[:, None], mask[:, h].shape).reshape(-1)
            model.fit(x[fit_mask & ~held], response[fit_mask & ~held])
            r = residual[:, h].copy().reshape(-1)
            r[fit_mask & held] = response[fit_mask & held] - model.predict(x[fit_mask & held])
            residual[:, h] = r.reshape(len(train), -1)
    # An intact four-week error vector, drawn from training only. This benchmark
    # does not claim realistic dependence between states.
    pool = residual.transpose(0, 2, 1).reshape(-1, 4)
    pool = pool[np.isfinite(pool).all(1)]
    if len(pool) < 30:
        raise ValueError('Too few complete training residual paths')
    rng = np.random.default_rng(seed)
    errors = pool[rng.integers(len(pool), size=(len(evaluate), 512, y.shape[-1]))].transpose(0, 1, 3, 2)
    return np.maximum(0, np.expm1(np.clip(future_anchor[:, None, None] + means[:, None] + errors, -12, 20)))


def turn(path):
    """First >=5% drop within two weeks, still >=5% below the crest one week later.

    path is [..., four future weeks plus current week, locations]. This is a
    local downturn event; four-week paths cannot identify the season maximum.
    """
    return (((path[..., 1, :] <= .95*path[..., 0, :]) & (path[..., 2, :] <= .95*path[..., 0, :])) |
            ((path[..., 2, :] <= .95*path[..., 1, :]) & (path[..., 3, :] <= .95*path[..., 1, :])))


def score_one(name, seed, data, corrected, panel, problem, output, benchmark=False, partial_cutoff=None):
    dates = panel['dates'].astype(str)
    origin = np.searchsorted(dates, data['context_end'])
    indices = [list(panel['locations']).index(loc) for loc in data['locations']]
    channel = list(panel['target_names']).index('nhsn_flu_admissions')
    admissions = panel['targets'][:, indices, channel]
    current, previous = admissions[origin], admissions[np.maximum(0, origin-1)]
    rising = (current > 1.05*previous) & (origin[:, None] > 0)
    _, _, changes, valid = growth_features(corrected)
    disagreement = valid.all(axis=(1, 2)) & (changes[:, 1, 0] > .05) & (changes[:, 1, 1] < changes[:, 0, 1]-.05)
    # Match the standard manager's October–May reference-date window.
    references = (np.asarray(data['context_end'], dtype='datetime64[D]') + np.timedelta64(7, 'D')).astype(str)
    in_season = np.isin(np.array([s[5:7] for s in references]),
                       ['10','11','12','01','02','03','04','05'])
    groups = {'all_oct_may': np.ones_like(rising), 'rising': rising, 'ed_slowing_admissions_rising': disagreement}
    horizons = [('1_2', np.arange(4) < 2), ('1_4', np.ones(4, dtype=bool))]
    if partial_cutoff is None:
        held_out = problem.fold_labels(dates) == problem.folds[0]
        seasonal = np.where(held_out[:, None] & np.isfinite(admissions), admissions, -np.inf)
        peak = seasonal.argmax(0)
        groups['within_two_weeks_of_season_peak'] = np.isfinite(seasonal).any(0) & (np.abs(origin[:, None]-peak[None]) <= 2)
    else:
        mature = np.asarray(data['target_dates'], dtype='datetime64[D]') + np.timedelta64(88, 'D') <= partial_cutoff
        groups['all_available'] = np.ones_like(rising)
        groups['all_available_12_weeks_old'] = np.ones_like(rising)
        horizons += [(str(h), np.arange(4) == h - 1) for h in range(1, 5)]
    records = []
    channels = [0] if benchmark else range(len(data['target_names']))
    for c in channels:
        for scale in (['natural','log'] if c == 0 else ['natural']):
            q = np.moveaxis(data['quantiles'][:, :, :, c], 0, -1)
            y = data['truth'][:, :, c]
            scores = scored(q.reshape(-1, len(LEVELS)), y.reshape(-1), scale)['wis'].to_numpy().reshape(y.shape)
            for geography, places in [('states_dc', data['locations'] != 'US'), ('US', data['locations'] == 'US')]:
                for period, select in groups.items():
                    window = in_season if not period.startswith('all_available') else np.ones_like(in_season)
                    for weeks, horizon in horizons:
                        keep = data['mask'][:, :, c].astype(bool) & select[:, None] & window[:, None, None] & places[None, None] & horizon[None, :, None]
                        if period == 'all_available_12_weeks_old':
                            keep &= mature[:, :, None]
                        records.append(dict(model=name, seed=seed, target=str(data['target_names'][c]), scale=scale,
                            geography=geography, period=period, weeks=weeks, tasks=int(keep.sum()),
                            wis=float(scores[keep].mean()) if keep.any() else np.nan))
    samples = data['samples'][:, :, :, 0]  # [N,M,H,L]
    base = np.stack([e['values'][-1, 0] for e in corrected])
    path = np.concatenate([np.broadcast_to(base[:, None, None], (*samples.shape[:2], 1, samples.shape[-1])), samples], axis=2)
    probability = turn(path).mean(1)
    truth = turn(np.concatenate([current[:, None], data['truth'][:, :, 0]], axis=1))
    eligible = rising & np.isfinite(current) & data['mask'][:, :3, 0].all(1) & np.stack([e['available'][-1, 0] for e in corrected]) & in_season[:, None]
    calibration = []
    for geography, places in [('states_dc',data['locations']!='US'),('US',data['locations']=='US')]:
        keep = eligible & places[None]
        for bin_index in range(5):
            use = keep & (np.minimum((probability*5).astype(int), 4) == bin_index)
            calibration.append(dict(model=name,seed=seed,geography=geography,bin=bin_index,cases=int(use.sum()),
                mean_probability=float(probability[use].mean()) if use.any() else np.nan,
                event_frequency=float(truth[use].mean()) if use.any() else np.nan))
        flagged = keep & (probability >= .5)
        calibration.append(dict(model=name,seed=seed,geography=geography,bin='all',cases=int(keep.sum()),
            brier=float(np.mean((probability[keep]-truth[keep])**2)) if keep.any() else np.nan,
            warnings=int(flagged.sum()), false_alarms=int((flagged & ~truth).sum()),
            events=int((keep & truth).sum())))
    return records, calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', default='flu-shared-wave-20261203')
    parser.add_argument('--skip-benchmark', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, help='Score a fixed completed seed subset')
    parser.add_argument('--output', help='Separate output directory for an interim analysis')
    parser.add_argument('--matched-seeds', action='store_true', help='Also summarize on seeds completed by every planned candidate')
    args = parser.parse_args()
    folder = Path('data/experiments')/args.experiment
    runs, complete = ranking_runs(folder, allow_incomplete=True)
    if args.seeds:
        runs = [r for r in runs if r['seed'] in args.seeds]
        expected = {(job['name'], seed) for job in read_jobs(folder) for seed in args.seeds}
        if {(r['name'], r['seed']) for r in runs} != expected:
            raise ValueError('Requested seeds are not complete for every planned candidate')
        complete = False
    if not runs:
        raise ValueError('No completed models to score')
    settings = json.loads((folder/'experiment.json').read_text())
    problem = Problem.load(settings['problem'])
    panel = load(settings['dataset'])
    metadata = json.loads(str(panel['metadata']))
    held_out = problem.folds[0]
    truth_day = np.datetime64(metadata['truth_day'])
    last_week = np.datetime64(metadata['end'])
    partial = last_week + np.timedelta64(1, 'D') < np.datetime64(cv.season_start(int(held_out[:4]) + 1))
    output = Path(args.output) if args.output else Path('output')/args.experiment
    output.mkdir(parents=True, exist_ok=True)
    rows, calibration, corrections, audit = [], [], {}, []
    baseline = next((r for r in runs if r['name']=='sampled_separate' and r['seed']==44), None)
    for run in runs:
        path = run['path']/f'eval_{problem.folds[0]}'
        with np.load(path/'corrected/forecasts.npz') as f:
            data = {k:f[k] for k in f.files}
        if data['filled'].any() or data.get('covariates_filled_flusight', np.array(False)).any():
            raise ValueError('Finalized history filled an archived-input evaluation')
        s = Scenario.from_string(run['config_id'])
        eps = cv.score_episodes(panel, problem, s, problem.folds[0])
        with (path/'nowcaster.pkl').open('rb') as f:
            corrected = pickle.load(f).apply_batch(eps)
        digest = hashlib.sha256()
        for field in ('values', 'available', 'covariates'):
            if field in corrected[0]:
                digest.update(np.stack([e[field] for e in corrected]).tobytes())
        digest = digest.hexdigest()
        if corrections.setdefault(run['seed'],digest) != digest:
            raise ValueError('Nowcast differs between architectures with the same seed')
        if not np.array_equal(data['context_end'], [e['context_dates'][-1] for e in corrected]):
            raise ValueError('Saved forecast/input origin misalignment')
        r,c = score_one(run['name'],run['seed'],data,corrected,panel,problem,output,
                        partial_cutoff=truth_day if partial else None)
        rows.extend(r);calibration.extend(c)
        manifest = json.loads((path/'manifest.json').read_text())
        targets = data['target_dates'][data['mask'].any(axis=(2,3))]
        audit.append(dict(model=run['name'],seed=run['seed'],corrected_input_sha256=digest,finalized_fills=0,
                          donor_seasons=sorted(manifest['reporting_errors']['donor_seasons']),
                          donor_windows=manifest['reporting_errors']['windows'], ed_history_corrected=bool(s.correction_ed),
                          first_origin=str(data['context_end'][0]), last_origin=str(data['context_end'][-1]),
                          first_target=min(targets), last_target=max(targets)))
        if run == baseline and not args.skip_benchmark:
            # Recreate exactly the baseline's artificially preliminary, cross-fitted histories.
            fold = cv.fold(panel,problem,s,problem.folds[0])
            keep = np.isin(cv.week_roles(panel['dates'],problem,s,problem.folds[0]), ['fit','validation'])
            bank = ReportingErrors(panel,problem,s,problem.folds[0],keep)
            pairs = real_pairs(panel,problem,s,problem.folds[0],keep)
            train = cross_correct(fold.train,bank,problem,s,44,pairs)
            samples = ridge_paths(train, corrected)
            benchmark_data = dict(data, samples=samples[:, :, :, None])
            benchmark_data['quantiles'] = np.floor(np.quantile(samples,LEVELS,axis=1)[:, :, :, None]+.5)
            r,c = score_one('ridge_admissions_and_ed_growth',44,benchmark_data,corrected,panel,problem,output,benchmark=True,
                            partial_cutoff=truth_day if partial else None)
            rows.extend(r);calibration.extend(c)
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'scores-by-seed.csv',index=False)
    keys=['model','target','scale','geography','period','weeks']
    aggregates = dict(wis=('wis', 'mean'), seed_sd=('wis', 'std'), seeds=('seed', 'nunique'), tasks_per_seed=('tasks', 'mean'))
    summary=frame.groupby(keys,dropna=False).agg(**aggregates).reset_index()
    summary.to_csv(output/'summary.csv',index=False)
    if args.matched_seeds:
        planned = {job['name'] for job in read_jobs(folder)}
        seeds = frame[frame['model'].isin(planned)].groupby('seed')['model'].nunique()
        matched = frame[frame['model'].isin(planned) & frame['seed'].isin(seeds.index[seeds == len(planned)])]
        matched_summary = matched.groupby(keys, dropna=False).agg(**aggregates).reset_index()
        matched_summary.to_csv(output/'matched-summary.csv', index=False)
    pd.DataFrame(calibration).to_csv(output/'turn-calibration.csv',index=False)
    (output/'audit.json').write_text(json.dumps(dict(complete=complete,checks=audit,
        training_seasons=cv.training_seasons(problem, s, held_out), evaluation_season=held_out,
        partial_season=bool(partial), outcome_snapshot=str(truth_day), last_panel_week=str(last_week),
        inputs='archive-only, shared correction trees per seed',
        turn_definition=turn.__doc__,score_description=__doc__),indent=2)+'\n')
    print(summary.query("target == 'nhsn_flu_admissions' and scale == 'log' and geography == 'states_dc' and weeks == '1_4'").to_string(index=False))
    print(f'Saved {output}; complete={complete}',flush=True)


if __name__ == '__main__':
    main()

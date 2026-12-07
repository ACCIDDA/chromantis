"""Freeze historical source experts and gates, then replay the exact Bes release and mixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from functools import lru_cache
import multiprocessing
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.build import context_end, for_hub, load
from chromantis.dataset.cv import season, season_start
from chromantis.dataset.episodes import episodes
from chromantis.evaluation.ensembles import combine
from chromantis.evaluation.quantiles import LEVELS
from chromantis.evaluation.standard import quantile_scores
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.planner import completed_runs
from chromantis.experiment.provenance import save, sha256
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

from experts import EXPERTS, fit_gate, fit_source, mixture_weights, weighted_quantiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'production-masked-signals-20261205'))
from manage import INPUT_HASHES, ISSUANCES, PROBLEM, PROBLEM_HASH, assert_sha, read
from score import QCOLS, input_fingerprint, official_tasks

sys.path.insert(0, str(HERE.parent / 'production-future-signals-20261205'))
from score_future import evaluate_native, masked_episode


NAME = 'flu-source-experts-20261206'
OUT = Path('output') / NAME
SPEC = HERE / 'protocol.json'
CONFIG = read(SPEC)
FROZEN = Path('data/experiments') / NAME
REFERENCE = Path('data/processed/panel.npz')
RESEARCH = Path('data/processed/panel-coverage.npz')
CURRENT = Path('data/operational-20261202/processed/panel.npz')
FORWARD = Path('data/experiments/flu-growth-20261206-forward-25')
ORIGINAL = Path('data/experiments/flu-production-masked-signals-20261205/protocol.json')
SENTINEL = ('ilinet_ili','clinical_lab_flu_pct_positive')
ARMS = ('Bes only','Equal weights','Learned static','Adaptive')
MID = int(np.flatnonzero(LEVELS == .5)[0])


@lru_cache
def panel(path):
    assert_sha(path, CONFIG['panels'][str(path)])
    return for_hub(load(path), 'flusight')


@lru_cache
def archive(path, covariates):
    p = panel(path)
    problem = Problem.load(PROBLEM)
    return episodes(p, problem, problem.targets, 12, 'archived', covariates,
                    horizons=problem.horizons, require_labels=False)


def older_admission_labels(episodes, following_year, p):
    """Replace all labels with age-12 admissions visible in the last pre-season archive."""
    cutoff = season_start(following_year)
    w = np.flatnonzero(p['issuance_dates'] < np.datetime64(cutoff))[-1]
    issuance = str(p['issuance_dates'][w])
    mature = str(np.datetime64(context_end(issuance)) - np.timedelta64(12*7, 'D'))
    idx = list(p['target_names']).index('nhsn_flu_admissions')
    days = {str(d): i for i,d in enumerate(p['dates'])}
    missing = np.full(len(p['locations']), np.nan, np.float32)
    source = p['asof_targets'][w, :, :, idx]
    out = []
    for e in episodes:
        values = np.stack([source[days[d]] if d <= mature and d in days else missing for d in e['target_dates']])
        seen = np.isfinite(values)
        out.append(dict(e, target_values=np.where(seen, values, 0.)[:, None],
                        target_available=seen[:, None]))
    return out, dict(archive=issuance, last_mature_week=mature, next_season_start=cutoff.isoformat())


def fit_sources(year):
    episodes_ = [e for e in archive(REFERENCE, SENTINEL)
                 if 2022 <= int(season(e['context_dates'][-1])[:4]) < year
                 and str(e['issuance']) < season_start(year).isoformat()]
    dated, info = older_admission_labels(episodes_, year, panel(REFERENCE))
    dated = [e for e in dated if e['target_available'].any()]
    models = [fit_source(dated, source) for source in EXPERTS[1:]]
    return models, dict(**info, sources={m.source: m.audit for m in models})


def test_episodes(held, covariates):
    if held == '2026-2027':
        rows = {e['issuance']: e for e in archive(CURRENT, covariates)}
        return [rows[day] for day in ISSUANCES]
    return [e for e in archive(RESEARCH, covariates)
            if season(e['target_dates'][0]) == held
            and date.fromisoformat(e['target_dates'][0]).month in (10,11,12,1,2,3,4,5)
            and e['available'][:, 0].any()]


def original_release():
    release = Path(CONFIG['release'])
    assert_sha(release, CONFIG['release_sha256'])
    r = read(release)
    if (r['problem'], r['view'], r['rule'], r.get('correction_strength', 1.)) != (PROBLEM, 'corrected', 'mixture', 1.):
        raise ValueError('This is not the original full-strength Bes release')
    return r


def bes_checkpoints(held):
    r = original_release()
    originals = []
    for m in r['recipes']['Bes']:
        path = Path(m['checkpoint'].replace('data/production-fits/', 'data/experiments/', 1))
        assert_sha(path/'model.pt', m['sha256'])
        m_ = read(path/'manifest.json')
        if m_['problem_sha256'] != PROBLEM_HASH or m_['dataset_sha256'] != CONFIG['panels'][str(REFERENCE)]:
            raise ValueError(f'{path} is not an original Bes fit')
        originals.append(dict(checkpoint=str(path), model_sha256=m['sha256'],
                              corrector_sha256=sha256(path/'nowcaster.pkl'), seed=m_['seed'],
                              scenario=m_['scenario']))
    if sorted(m['seed'] for m in originals) != CONFIG['current_bes_seeds']:
        raise ValueError('Unexpected Bes release seeds')
    if held == '2026-2027':
        return sorted(originals, key=lambda m: m['seed'])

    # Forward-only historical architecture refits, fixed in both membership and recipe.
    base = Scenario.from_string(originals[0]['scenario'])
    forward = replace(base, error_reference='', error_seasons='latest').scenario_string
    seeds = CONFIG['historical_bes_seeds']
    rows, _ = completed_runs(FORWARD, seeds=seeds)
    known = []
    for row in rows:
        if row['name'] != 'Bes':
            continue
        path = FORWARD / row['attempt'] / f'eval_{held}'
        m = read(path/'manifest.json')
        if (m['seed'], m['scenario'], m['dataset_sha256'], m['reporting_errors']['donor_season']) != (
            row['seed'], forward, CONFIG['panels'][str(RESEARCH)], '2024-2025'
        ):
            raise ValueError(f'{path} is not the specified forward Bes recipe')
        if m['fold']['training_seasons'] != ['2022-2023','2023-2024','2024-2025']:
            raise ValueError(f'{path} was trained on different seasons')
        known.append(dict(checkpoint=str(path), seed=row['seed'], scenario=forward,
                          model_sha256=sha256(path/'model.pt'), corrector_sha256=sha256(path/'nowcaster.pkl')))
    if sorted(m['seed'] for m in known) != seeds:
        raise ValueError('Missing predeclared historical Bes seeds')
    return sorted(known, key=lambda m: m['seed'])


def each_bes(item):
    held, member = item
    torch.set_num_threads(1)
    path = Path(member['checkpoint'])
    assert_sha(path/'model.pt', member['model_sha256'])
    assert_sha(path/'nowcaster.pkl', member['corrector_sha256'])
    scenario = Scenario.from_string(member['scenario'])
    if scenario.lookback != 12 or scenario.covariate_set != 'none' or scenario.forecast_view != 'corrected':
        raise ValueError('Unexpected archived input contract for Bes')
    histories = [masked_episode(e, 'all', ()) for e in test_episodes(held, ())]
    with (path/'nowcaster.pkl').open('rb') as f:
        tree = pickle.load(f)
    if tree.strength != 1.:
        raise ValueError('Expected the original full-strength Bes correction')
    corrected = tree.apply_batch(histories)
    model = load_model(torch.load(path/'model.pt', map_location='cpu', weights_only=False)).eval()
    problem = Problem.load(PROBLEM)
    sliced = ForecastSlice(model, problem.future_indices(scenario))
    q = evaluate_native(sliced, corrected, member['seed'])
    detail = dict(**member, raw_inputs_sha256=input_fingerprint(histories),
                  corrected_inputs_sha256=input_fingerprint(corrected))
    return q, detail


def bes_forecasts(held, workers):
    checkpoints = bes_checkpoints(held)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        records = list(pool.map(each_bes, [(held, m) for m in checkpoints]))
    values, audit = zip(*records)
    q = combine([dict(channels=[0,1], values=np.stack(values))], 0, 'mixture')
    return np.floor(q+.5), list(audit)


def forecasts(held, models, workers):
    rows = test_episodes(held, SENTINEL)
    bes_rows = test_episodes(held, ())
    if len(rows) != len(bes_rows) or any(
        a['issuance'] != b['issuance'] or a['target_dates'] != b['target_dates']
        or a['locations'] != b['locations']
        or not np.array_equal(a['values'], b['values']) or not np.array_equal(a['available'], b['available'])
        for a,b in zip(rows,bes_rows)
    ):
        raise ValueError('Source expert and Bes archive contexts differ')
    bes, audit = bes_forecasts(held, workers)
    sources = [m.forecast(rows) for m in models]
    q = [bes, *[x[0] for x in sources]]
    number, locations = len(rows), len(rows[0]['locations'])
    eligible = np.stack([np.ones((number, locations),bool), *[x[1] for x in sources]], axis=-1)
    quality = np.stack([x[2] for x in sources], axis=-1)
    grid = np.stack([np.moveaxis(x, 0, -1) for x in q], axis=-2)
    if grid.shape != (number, 4, locations, len(EXPERTS), len(LEVELS)) or not np.isfinite(grid).all():
        raise ValueError('Bes and source expert forecast grids differ')
    if (grid < 0).any() or (np.diff(grid, axis=-1) < 0).any():
        raise ValueError('An expert produced invalid or crossing count quantiles')
    return rows, grid, eligible, quality, audit


def fit(workers):
    path = FROZEN/'gate.json'
    receipt = FROZEN/'gate.sha256'
    if path.exists():
        assert_sha(path, receipt.read_text().strip())
        assert_sha(FROZEN/'source-experts.pkl', read(path)['expert_artifact_sha256'])
        print(f'Already frozen at {path}')
        return
    train_25, expert_audit_25 = fit_sources(2025)
    train_26, expert_audit_26 = fit_sources(2026)
    rows, q, eligible, quality, bes_audit = forecasts('2025-2026', train_25, workers)
    labeled, maturity = older_admission_labels(rows, 2026, panel(REFERENCE))
    if maturity['archive'] != '2026-07-29':
        raise ValueError('Unexpected historical gate-label cutoff')
    outcome = np.stack([r['target_values'][:,0] for r in labeled])
    observed = np.stack([r['target_available'][:,0] for r in labeled])
    observed[..., np.asarray(rows[0]['locations']) == 'US'] = False
    issued, horizon, location = np.where(observed)
    date_ = np.asarray([e['issuance'] for e in rows])
    selected = fit_gate(q[observed], outcome[observed], horizon, quality[issued,location],
                        eligible[issued,location], date_[issued])
    FROZEN.mkdir(parents=True, exist_ok=True)
    artifact = FROZEN/'source-experts.pkl'
    temporary = artifact.with_suffix('.tmp')
    temporary.write_bytes(pickle.dumps(train_26, protocol=5))
    temporary.replace(artifact)
    save(path, dict(**selected, **maturity, gate_first_issue=min(date_[issued]), gate_last_issue=max(date_[issued]),
                    tasks_by_horizon=np.bincount(horizon, minlength=4).tolist(), historical_bes=bes_audit,
                    past_source_fits=expert_audit_25, deployment_source_fits=expert_audit_26,
                    input_archive_sha256s={str(p): CONFIG['panels'][str(p)] for p in (REFERENCE,RESEARCH)},
                    protocol_sha256=sha256(SPEC), expert_artifact_sha256=sha256(artifact)))
    hash_ = sha256(path)
    receipt.write_text(hash_ + '\n')
    print(f'Froze gates from {selected["tasks"]} historical state/DC tasks across {selected["weeks"]} issues: {hash_}',
          flush=True)


def match_current(rows):
    task = official_tasks(read(ORIGINAL))
    task = task[task.observed_available & task.target.eq('wk inc flu hosp')].copy().reset_index(drop=True)
    states = (pd.read_csv('data/metadata/locations.csv',dtype=str).set_index('location').abbreviation.to_dict())
    matching = {e['target_dates'][0]: i for i,e in enumerate(rows)}
    location = {loc: j for j,loc in enumerate(rows[0]['locations'])}
    issues = task.reference_date.map(matching).to_numpy()
    horizons = task.horizon.to_numpy()
    locations = task.location.map(states).map(location).to_numpy()
    for task_row, i, h, j in zip(task.itertuples(index=False), issues, horizons, locations):
        e = rows[i]
        if (task_row.target_end_date != e['target_dates'][h]
                or task_row.observed != e['target_values'][h,0,j] or not e['target_available'][h,0,j]):
            raise ValueError('Current replay and official matched tasks differ in date or outcome')
    return task, issues, horizons, locations


def score_current(workers):
    gate_path = FROZEN/'gate.json'
    gate = read(gate_path)
    if gate['protocol_sha256'] != sha256(SPEC):
        raise ValueError('Refusing to score a changed protocol')
    artifact = FROZEN/'source-experts.pkl'
    assert_sha(artifact, gate['expert_artifact_sha256'])
    ending_hash = (FROZEN/'gate.sha256').read_text().strip()
    assert_sha(gate_path, ending_hash)
    models = pickle.loads(artifact.read_bytes())
    if [m.source for m in models] != list(EXPERTS[1:]):
        raise ValueError('Frozen sources differ from the declared protocol')
    rows, grid, available, quality, audit = forecasts('2026-2027', models, workers)
    tasks, i, h, j = match_current(rows)
    q, eligible, source_quality = grid[i,h,j], available[i,j], quality[i,j]
    fixed = eligible / eligible.sum(1, keepdims=True)
    weights = [fixed, *[mixture_weights(np.asarray(gate['gates'][a]['coefficients']), h, source_quality, eligible)
                       for a in ('learned_static','adaptive')]]
    if any(not np.allclose(w.sum(1),1.) or (w[~eligible] != 0).any() for w in weights):
        raise ValueError('Weights changed the common eligibility contract')
    answers = [q[:,0], *[weighted_quantiles(q,w) for w in weights]]
    singleton = eligible.sum(1) == 1
    if not all(np.array_equal(values[singleton], q[singleton, 0]) for values in answers):
        raise ValueError('Bes-only tasks failed to match released Bes quantiles')
    summary_rows, errors, cell_scores = [], [], {}
    median = np.log1p(q[:,:,MID])
    spread = (np.where(eligible, median, -np.inf).max(1) - np.where(eligible, median, np.inf).min(1))
    scenarios = [('all',np.ones(len(q),bool)), ('both_sources',eligible[:,1:].all(1)),
                 ('ED_unavailable',~eligible[:,1]), ('sentinel_unavailable',~eligible[:,2]),
                 ('Bes_only_support',singleton), ('ED_available',eligible[:,1]),
                 ('sentinel_available',eligible[:,2]), ('high_disagreement',spread >= np.log(1.25)),
                 ('lower_disagreement',spread < np.log(1.25))]
    geo = tasks.geography.to_numpy()
    observed = tasks.observed.to_numpy()
    for model, pred, support in [(a,v,np.ones(len(q),bool)) for a,v in zip(ARMS,answers)] + [
        (EXPERTS[k], q[:,k], eligible[:,k]) for k in (1,2)] + [
        ('Actual submissions', tasks[QCOLS].to_numpy(), np.ones(len(q),bool))]:
        for scale in ('natural','log1p'):
            x,y = (np.log1p(pred),np.log1p(observed)) if scale == 'log1p' else (pred,observed)
            scored = quantile_scores(x,y)
            if scale == 'log1p':
                cell_scores[model] = scored.wis.to_numpy()
            for slice_, selected in scenarios:
                for geography in ('states_dc','US'):
                    active = selected & support & (geo == geography)
                    for horizon in [None,*range(4)]:
                        use = active if horizon is None else active & (h == horizon)
                        if use.any():
                            summary_rows.append(dict(model=model, view=slice_, geography=geography, scale=scale,
                                horizon='all' if horizon is None else horizon, tasks=int(use.sum()),
                                **scored.loc[use].mean().to_dict()))
    for a,b in [(0,1),(0,2),(1,2)]:
        for geography in ('states_dc','US'):
            paired = (geo == geography) & eligible[:,a] & eligible[:,b]
            pair = pd.DataFrame(dict(issue=tasks.reference_date, a=median[:,a]-np.log1p(observed),
                                     b=median[:,b]-np.log1p(observed))).loc[paired]
            week = pair.groupby('issue')[['a','b']].mean()
            errors.append(dict(first=EXPERTS[a],second=EXPERTS[b],geography=geography,tasks=len(pair),
                            weeks=len(week), cell_error_correlation=pair.a.corr(pair.b),
                            weekly_mean_error_correlation=week.a.corr(week.b)))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(OUT/'score-summary.csv',index=False)
    pd.DataFrame(errors).to_csv(OUT/'expert-error-correlations.csv',index=False)
    out = tasks.drop(columns=QCOLS).assign(ED_available=eligible[:,1], sentinel_available=eligible[:,2],
                                           disagreement_log1p=spread)
    for arm, w in zip(ARMS[1:],weights):
        for k, name in enumerate(EXPERTS):
            out[f'{arm}_{name}'] = w[:,k]
    out.to_csv(OUT/'task-weights.csv',index=False)
    paired = out[out.geography.eq('states_dc')].copy()
    names = list(ARMS)
    for name in names:
        paired[name] = cell_scores[name][geo == 'states_dc']
    by_issue = paired.groupby('reference_date')[names].agg(['sum','size'])
    rng = np.random.default_rng(20261206)
    blocks = (rng.integers(0,len(by_issue),(10000,2,1))+np.arange(4))%len(by_issue)
    intervals = []
    for left,right in [('Bes only','Equal weights'),('Bes only','Adaptive'),('Equal weights','Adaptive'),
                       ('Learned static','Adaptive')]:
        difference = (by_issue[right]['sum']-by_issue[left]['sum']).to_numpy()
        support = by_issue[left]['size'].to_numpy()
        sampled = difference[blocks].sum((1,2)) / support[blocks].sum((1,2))
        intervals.append(dict(reference=left,comparison=right,change=float(difference.sum()/support.sum()),
                              four_week_interval=np.quantile(sampled,[.025,.975]).tolist()))
    assert_sha(gate_path, ending_hash)
    save(OUT/'audit.json',dict(gate_sha256=ending_hash, source_experts_sha256=sha256(artifact),
                              protocol_sha256=sha256(SPEC), current_bes=audit,
                              current_panel_sha256=CONFIG['panels'][str(CURRENT)], tasks=len(q),
                              bes_only_tasks=int(singleton.sum()), uncertainty=intervals))
    print(f'Scored {len(q)} matched actual-submission admission tasks with the frozen gate {ending_hash}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit','score','rank'))
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    assert_sha('data/metadata/locations.csv', INPUT_HASHES['data/metadata/locations.csv'])
    if args.stage == 'fit':
        fit(args.workers)
    elif args.stage == 'score':
        score_current(args.workers)
    else:
        f = pd.read_csv(OUT/'score-summary.csv')
        print(f[(f.view == 'all') & (f.scale == 'log1p') & (f.horizon == 'all') & (f.geography == 'states_dc')][
            ['model','tasks','wis']].to_string(index=False))


if __name__ == '__main__':
    main()

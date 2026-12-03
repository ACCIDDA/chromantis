"""Calendar test (2 Dec 2026): the 4-week and full-season MetroCast recipes, each with and without the calendar
input, scored on identical held-out cells at Hub weeks 0-3.

Every fit is a leave-one-season-out fit over 2022-23..2025-26 (experiments metrocast-cal0-cv, 4 seeds, and
metrocast-cal0-cvlong, 3 seeds), labels future local flu ED %. Each fold's model forecasts the held-out season's
episodes built from that run's own problem (revised inputs in every season, including 2025-26, unlike the October
CV which replayed 2025-26 archives). Cells kept: (fold, forecast origin, location, week 0-3) present for all four
recipes. Each recipe is scored from its seed-averaged quantiles, plus equal mixtures of the 4-week and full-season
recipes (quantile averages). WIS from the 9 quantile levels of the October CV (0.025-0.975) on the natural scale (proportion x 100 = ED percentage points); lower is better.
Writes experiments/metrocast-cal0-20261202/cross-cells.parquet and prints the summaries.
Run in the campaign folder: PYTHONPATH=src:scripts .venv/bin/python experiments/metrocast-cal0-20261202/score_cross.py
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from chromantis.dataset.build import load
from chromantis.dataset.cv import score_episodes
from chromantis.evaluation.standard import quantile_scores
from chromantis.experiment.planner import collect
from chromantis.experiment.training import evaluate
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from score_metrocast_confirmation import LEVELS

OUT = Path('experiments/metrocast-cal0-20261202')
QC = [f'q{x:g}' for x in LEVELS]
PARTIAL = os.environ.get('PARTIAL') == '1'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(8)
rows, panels = [], {}
for exp in ['metrocast-cal0-cv', 'metrocast-cal0-cvlong']:
    folder = Path('data/experiments') / exp
    for r in collect(folder):
        # PARTIAL=1 (2 Dec, to read finished folds early): also running fits, with only their finished folds.
        if r['status'] != 'complete' and not (PARTIAL and r['status'] == 'running' and r.get('attempt')):
            continue
        run = folder / r['attempt']
        manifest = json.loads((run / 'manifest.json').read_text())
        problem, scenario = Problem.load(manifest['problem']), Scenario.from_string(r['scenario'])
        panel = panels.setdefault(problem.panel, load(problem.panel))
        for fold in manifest['folds']:
            if not (run / f'eval_{fold}' / 'model.pt').exists():
                continue
            out = run / f'eval_{fold}' / 'cross-revised-inputs'
            if not (out / 'forecasts.npz').exists():
                model = load_model(torch.load(run / f'eval_{fold}' / 'model.pt', map_location='cpu', weights_only=False)).to(device)
                torch.manual_seed(r['seed'])
                out.mkdir(exist_ok=True)
                evaluate(model, score_episodes(panel, problem, scenario, fold), 512, device, out)
            with np.load(out / 'forecasts.npz') as f:
                idx = [int(np.flatnonzero(np.isclose(f['quantile_levels'], q))[0]) for q in LEVELS]
                q = f['quantiles'][idx, :, :4, 0, :]                       # [levels, origins, weeks 0-3, locations]
                n, h, l = q.shape[1:]
                d = pd.DataFrame(dict(origin=np.repeat([str(v) for v in f['context_end']], h * l),
                                      location=np.tile(f['locations'], n * h), week=np.tile(np.repeat(np.arange(h), l), n),
                                      observed=f['truth'][:, :4, 0, :].reshape(-1), available=f['mask'][:, :4, 0, :].reshape(-1),
                                      median=q[int(np.flatnonzero(np.isclose(LEVELS, 0.5))[0])].reshape(-1)))
                qq = q.reshape(len(LEVELS), -1).T
            d[QC] = qq
            d = d[d.available].copy()
            rows.append(d.drop(columns='available').assign(recipe=r['name'], seed=r['seed'], fold=fold))
            print('scored', exp, r['name'], r['seed'], fold, flush=True)
x = pd.concat(rows)
x.to_parquet(OUT / ('cross-cells-partial.parquet' if PARTIAL else 'cross-cells.parquet'), index=False)
key = ['fold', 'origin', 'location', 'week']
# Every recipe is scored from its seed-averaged quantiles (quantile averaging); the two-model mixtures average
# the seed-averaged quantiles of the 4-week and the full-season recipe with equal weight.
m = x.groupby(['recipe'] + key)[QC + ['observed']].mean().reset_index()
m = m[m.groupby(key).recipe.transform('nunique') == m.recipe.nunique()]
pairs = {'mix 4wk+full, calendar': ('r010_c08', 'full_season_finalist_1'),
         'mix 4wk+full, no calendar': ('r010_c08_cal0', 'full_season_finalist_1_cal0')}
for name, (a, b) in pairs.items():
    if {a, b} <= set(m.recipe):
        u, v = (m[m.recipe == k].set_index(key) for k in (a, b))
        mix = ((u[QC] + v[QC]) / 2).assign(observed=u.observed, recipe=name).reset_index()
        m = pd.concat([m, mix], ignore_index=True)
m['wis'] = quantile_scores(m[QC].to_numpy(), m.observed.to_numpy(), LEVELS).wis.to_numpy() * 100
m['median'] = m[QC[int(np.flatnonzero(np.isclose(LEVELS, 0.5))[0])]]
m['bias'] = np.log((m['median'] + 1e-4) / (m.observed + 1e-4))
m['month'] = pd.to_datetime(m.origin).dt.month
grow = m[m.month.isin([10, 11, 12])]
pd.set_option('display.width', 200)
for name, d in [('All held-out weeks', m), ('Forecast origins in October-December', grow)]:
    print(f'\n{name}: mean WIS (ED percentage points), weeks 0-3, identical cells; recipes = columns')
    print(d.pivot_table(index='fold', columns='recipe', values='wis', aggfunc='mean').round(4).to_string())
    print(d.pivot_table(index='week', columns='recipe', values='wis', aggfunc='mean').round(4).to_string())
    print('median log(forecast median / observed), negative = too low')
    print(d.pivot_table(index='fold', columns='recipe', values='bias', aggfunc='median').round(3).to_string())

"""BDBV projection for one hub round: nowcast of the incomplete weeks, then a Chromantis ensemble.

1. Nowcast. The five newest onset weeks are still growing between hub releases. Half the 100 draws
   come from the daily-delay nowcast (`ebola_daily_nowcast.py`, trend days: onset-to-report delay in
   days from the case-level delay file, newest days pulled toward the recent daily trend), half from
   the release-pair nowcast (`ebola_nowcast.py`: growth per lag between consecutive releases). Health
   zones get cases negative binomial, so zones reporting zero can gain cases; provinces and the
   country are sums of their health zones. The draws are seeded, so every fit job sees the same 100
   nowcast draws. Until the 21 Nov round all draws came from the release-pair nowcast (`--nowcast
   pairs`); the half-half mix scored national WIS 19.9 against 25.3 and health-zone WIS 0.80 against
   0.84 on the 24 Oct-15 Nov releases scored on the 22 Nov counts.
   From the 12 Dec round (resubmitted 7 Dec, `--nowcast sitrep`) the daily-delay half is replaced by
   province trends fitted to the hub's onset days and the INSP situation reports, with the hub's
   entry lag fitted per province (`ebola_sitrep_nowcast.py`); on the 24 Oct-29 Nov releases scored on
   the 6 Dec counts (weeks at least two weeks old) it scored national WIS 19.9 against 23.4, province
   3.58 against 3.89, health zone 0.768 against 0.787. The 12 Dec round was first submitted with `mix`.
2. Models (`fit`). Each recipe x seed is retrained on West Africa 2014-15, Kivu 2018-20 and BDBV
   weeks through five weeks before the last data week (latest values), with no held-out window, and samples the 1-4 weeks
   after the last data week from every nowcast draw.
3. Trajectories (`merge`). Trajectory i = nowcast draw i + the forecast that model (i mod n_models)
   sampled from draw i, so all models contribute equally and every trajectory has its own
   nowcast. Future weeks are reconciled top-down within each trajectory: the national value is
   kept, provinces are scaled to sum to it and health zones to their province (rounded so the
   sums stay exact). Writes the hub CSV (100 samples per location) and a summary.

History: until 27 Oct this script fitted one recipe (r027_child12, 4 seeds x 25 draws) in one
process; the five-window rescoring then favoured a three-recipe ensemble. The first ensemble
(27 Oct) used a fixed completion multiplier per lag, which kept zones reporting zero at zero,
and left future weeks unreconciled (national about 96 cases above the sum of health zones).
From the 7 Nov round the hub requires a `forecast_date` column (the date the model was run).

Round dates. `--release` (hub target-data as_of) and `--forecast-date` set the round; the last data week
is the release's newest week, the reference date one week later, training runs through five weeks before
the last data week. Until 7 Dec these were constants edited every round; they became arguments so past
rounds can be replayed end to end (`ebola_replay.sbatch`), with `--panel` pointing at a panel built from
that release (`build_ebola.py --release`). With several `--nowcast` values, fit trains each model once
and samples it from every nowcast's draws, into OUT/<nowcast>/. The nowcast draws are computed once per
nowcast folder and saved (draws-<nowcast>-<release>.npz), so fit and merge use the same draws; until 7 Dec
merge recomputed them and differed slightly from the fit jobs' draws.

    .venv/bin/python scripts/ebola_project.py fit --recipe top035_r020_child09 --seeds 42 43 44 45 --out DIR --device cuda
    .venv/bin/python scripts/ebola_project.py merge --out DIR --model-id UNC-Chromantis
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from chromantis.dataset.cv import masked
from chromantis.dataset.episodes import calendar, episodes
from chromantis.experiment import training
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from ebola_noise import InputNoise
from ebola_daily_nowcast import DailyNowcast
from ebola_nowcast import Nowcast
from ebola_sitrep_nowcast import ProvinceTrend

# Selected by the five-window rescoring (experiments/ebola-20261026/rescore-multi-rank.csv):
# the best recipe (pools locations, no outbreak-total input), the best with the outbreak-total
# summaries, and the best without pooling across locations (outbreak-total growth input).
RECIPES = {
    'top035_r020_child09': 'growth_anchor=1,lookback=6,count_transform=sqrt,geography=0,spatial=pooled,decoder=residual2,'
                           'noise=local,latent=32,width=256,epochs=160,members=32,lr=0.0003,annual_calendar=0,'
                           'weight_decay=0.0001,covariate_encoder=summary,log_loss_weight=0.25,covariate_dropout=0.25,'
                           'forecast_view=raw',
    'top004_r026_child20': 'growth_anchor=1,lookback=6,count_transform=sqrt,geography=0,spatial=pooled,decoder=residual2,'
                           'decoder_blocks=2,noise=local,latent=4,width=128,epochs=160,batch_size=32,members=16,'
                           'annual_calendar=0,weight_decay=0.0001,covariate_encoder=summary,covariate_set=outbreak,'
                           'log_loss_weight=1.0,covariate_dropout=0.25,forecast_view=raw',
    'top045_r017_child03': 'growth_anchor=1,lookback=6,count_transform=sqrt,geography=0,dynamics=0,decoder=residual2,'
                           'noise=local,latent=4,epochs=160,batch_size=32,members=16,annual_calendar=0,weight_decay=0.0001,'
                           'covariate_encoder=growth,covariate_set=outbreak,log_loss_weight=1.0,forecast_view=raw',
}
RELEASE = '2026-12-20'       # default round: latest hub target-data release (`as_of`); the 19 Dec round used 13 Dec
FORECAST_DATE = '2026-12-22'  # the day the model is run; the hub checks it against the PR date
TRAIN_WEEKS_BEHIND = 5       # training stops five weeks before the last data week: later BDBV weeks are still growing
DRAWS = 100


class Setup:
    """Panel, BDBV metadata, latest release and the nowcast draws shared by fit and merge."""

    def __init__(self, args, nowcast, folder):
        hub = args.hub
        self.problem = Problem.load('problems/ebola-bdbv-screen.json')
        if args.panel:   # a panel built from an earlier release (build_ebola.py --release)
            self.problem = dataclasses.replace(self.problem, panel=f'{args.panel}/panel.npz', locations=f'{args.panel}/locations.csv')
        with np.load(self.problem.panel) as d:
            self.panel = {k: d[k] for k in d.files}
        self.dates = self.panel['dates'].astype(str)
        self.locations = self.panel['locations'].astype(str)
        self.meta = pd.read_csv(self.problem.locations).set_index('location').loc[self.locations]
        self.bdbv = (self.meta.outbreak == 'bdbv-2026').to_numpy()
        t = pd.read_csv(Path(hub) / 'target-data/time-series.csv')
        self.release, self.forecast_date = args.release, args.forecast_date
        self.reported = t[t.as_of == self.release].pivot(index='target_end_date', columns='location', values='observation')
        last = pd.Timestamp(self.reported.index.max())
        self.last = str(last.date())
        self.reference_date = str((last + pd.Timedelta(weeks=1)).date())
        self.train_until = str((last - pd.Timedelta(weeks=args.train_behind)).date())
        if self.dates[-1] != self.last:
            raise ValueError(f'Panel ends {self.dates[-1]}, release {self.release} ends {self.last}: build the panel from that release')
        first = str(np.datetime64(self.last) - np.timedelta64(28, 'D'))   # lags 0-4
        self.recent = [str(w) for w in self.dates if first <= w <= self.last]
        self.hz = [c for c in self.locations if self.meta.outbreak[c] == 'bdbv-2026' and self.meta.level[c] == 'local']
        self.provinces = [c for c in self.locations if self.meta.outbreak[c] == 'bdbv-2026' and self.meta.level[c] == 'middle']
        # Children by code (CD-TO-15 belongs to CD-TO), never by name.
        self.kids = {p: [h for h in self.hz if h.rsplit('-', 1)[0] == p] for p in self.provinces}
        if not all(self.kids.values()):
            raise ValueError(f'Provinces without health zones: {[p for p, k in self.kids.items() if not k]}')
        self.nowcast = nowcast
        cache = Path(folder) / f'draws-{nowcast}-{self.release}.npz'
        if cache.exists():
            with np.load(cache) as d:
                if list(d['hz'].astype(str)) != self.hz or list(d['weeks'].astype(str)) != self.recent:
                    raise ValueError(f'{cache} was made for other health zones or weeks')
                self.draws = d['draws']
            return
        base = Nowcast(self.hz, hub, until=self.release)
        if nowcast == 'pairs':
            model = base
        elif nowcast == 'mix':
            model = DailyNowcast(base, hub, days='trend', mix=.5)
        else:   # sitreps uploaded up to the end of the forecast date
            lead = (pd.Timestamp(self.forecast_date) - pd.Timestamp(self.release)).days + 1
            model = ProvinceTrend(base, hub, fit_lag=True, mix=.5, lead=lead)
        self.draws = np.asarray(model.sample(self.release, self.recent, DRAWS))
        tmp = cache.with_suffix(f'.{os.getpid()}.tmp.npz')   # parallel fit jobs: whole files only, one temporary file per job
        np.savez(tmp, draws=self.draws, hz=np.array(self.hz), weeks=np.array(self.recent))
        tmp.replace(cache)

    def full_panel(self, hz_values):
        """Panel copy with the BDBV incomplete weeks replaced by one draw; parents are sums."""
        p, meta, locations = dict(self.panel), self.meta, list(self.locations)
        y = self.panel['targets'][..., 0].copy()
        rows = [list(self.dates).index(w) for w in self.recent]
        frame = pd.DataFrame(hz_values, columns=self.hz)
        for c in self.hz:
            y[rows, locations.index(c)] = frame[c]
        for c in self.provinces:
            y[rows, locations.index(c)] = frame[self.kids[c]].sum(1)
        y[rows, locations.index('CD')] = frame.sum(1)
        p['targets'] = y[..., None]
        parent = [meta.parent[c] if isinstance(meta.parent[c], str) and meta.parent[c] else c for c in locations]
        idx = {c: i for i, c in enumerate(locations)}
        top = {o: meta.index[(meta.outbreak == o) & (meta.level == 'top')][0] for o in meta.outbreak.unique()}
        p['covariates'] = np.stack([y[:, [idx[c] for c in parent]], y[:, [idx[top[meta.outbreak[c]]] for c in locations]]],
                                   -1).astype(np.float32)
        return p


def fit(args):
    folders = {n: Path(args.out) / n if len(args.nowcast) > 1 else Path(args.out) for n in args.nowcast}
    for f in folders.values():
        f.mkdir(exist_ok=True)
    setups = [Setup(args, n, folders[n]) for n in args.nowcast]
    s = setups[0]
    recipe = args.recipe_string or RECIPES[args.recipe]
    recipe += ',' + args.recipe_extra if args.recipe_extra else ''
    problem, scenario = s.problem, Scenario.from_string(recipe)
    names = problem.input_names(scenario.input_set), problem.covariate_names(scenario.covariate_set)
    keep = s.dates <= s.train_until
    tp = masked(s.panel, keep)
    if args.bdbv_only:   # West Africa and Kivu weeks unavailable: no episode or label from them
        tp['targets'] = np.where(s.bdbv[None, :, None], tp['targets'], np.nan).astype(np.float32)
    train = [e for e in episodes(tp, problem, names[0], scenario.lookback, 'scheduled_final', names[1],
                                 horizons=problem.model_horizons(scenario)) if e['context_dates'][-1] in set(s.dates[keep])]
    pop = problem.populations(train[0]['locations'])
    origins = {u.nowcast: [next(e for e in episodes(u.full_panel(d), problem, names[0], scenario.lookback, 'scheduled_final',
                                                     names[1], horizons=problem.horizons, require_labels=False)
                                if e['context_dates'][-1] == u.last) for d in u.draws] for u in setups}
    device = torch.device(args.device)
    for seed in args.seeds:
        torch.manual_seed(seed)
        noise = InputNoise(problem, args.input_noise, args.noise_bias, args.noise_spread) if args.input_noise or args.noise_bias else None   # see ebola_noise.py
        model, _ = training.fit_models(train, None, train, problem, scenario, seed, device, pop, augmenter=noise)
        # Sample on the CPU: fitted input scales stay CPU tensors, and 100 forward passes are cheap.
        model = model.cpu().eval()
        for nowcast, starts in origins.items():
            samples = []
            for e in starts:
                tensor = lambda x: torch.as_tensor(x[None])
                with torch.no_grad():
                    out = model(values=tensor(e['values']), available=tensor(e['available']),
                                calendar=torch.as_tensor(calendar([e['context_dates'][-1]])),
                                covariates=tensor(e['covariates']) if 'covariates' in e else None, members=1,
                                locations=list(e['locations'])).numpy()[0, 0]
                samples.append(out[:, 0, :])
            np.savez_compressed(folders[nowcast] / f'samples-{args.recipe}-s{seed}.npz', samples=np.array(samples),
                                target_dates=np.array(starts[0]['target_dates']), locations=s.locations,
                                recipe=recipe, seed=seed, input_noise=args.input_noise)
        print(f'{args.recipe} seed {seed} done', flush=True)


def split(total, weights, fallback):
    """Integers summing exactly to `total`, proportional to `weights` (else `fallback`, else equal)."""
    w = weights if weights.sum() > 0 else fallback if fallback.sum() > 0 else np.ones_like(weights)
    raw = total * w / w.sum()
    out = np.floor(raw)
    out[np.argsort(raw - out)[::-1][:int(round(total - out.sum()))]] += 1   # largest remainders
    return out


def reconcile(future, recent, s, idx):
    """Top-down within one trajectory: keep the national count, provinces sum to it, zones to their province.

    future: [horizons, locations] model samples; recent: [locations] sum of the trajectory's last three
    nowcast weeks, used as shares where the model puts zero on every child."""
    out = np.round(future)
    for h in range(len(out)):
        total = out[h, idx['CD']]
        p = [idx[c] for c in s.provinces]
        out[h, p] = split(total, future[h, p], recent[p])
        for c in s.provinces:
            z = [idx[k] for k in s.kids[c]]
            out[h, z] = split(out[h, idx[c]], future[h, z], recent[z])
    return out


def merge(args):
    if len(args.nowcast) > 1:
        raise ValueError('merge one nowcast at a time, from its own folder')
    s = Setup(args, args.nowcast[0], args.out)
    out = Path(args.out)
    files = sorted(out.glob('samples-*.npz'))
    models = [np.load(f) for f in files]
    target_dates = list(models[0]['target_dates'].astype(str))
    rows = [list(s.dates).index(w) for w in s.recent]
    idx = {c: i for i, c in enumerate(s.locations)}
    paths = []
    for i, draw in enumerate(s.draws):
        now = s.full_panel(draw)['targets'][rows, :, 0]
        future = reconcile(np.maximum(models[i % len(models)]['samples'][i], 0), now[-3:].sum(0), s, idx)
        paths.append(np.concatenate([now, future], 0)[:, s.bdbv])
    paths = np.array(paths)                          # [100 trajectories, weeks, BDBV locations]
    weeks, locations = s.recent + target_dates, s.locations[s.bdbv]
    np.savez_compressed(out / 'trajectories.npz', paths=paths, weeks=np.array(weeks), locations=locations,
                        model_for_trajectory=np.array([files[i % len(files)].stem for i in range(DRAWS)]))
    summary, hub = [], []
    for j, w in enumerate(weeks):
        for i, c in enumerate(locations):
            v = paths[:, j, i]
            summary.append(dict(week=w, location=c, kind='nowcast' if w <= s.last else 'forecast',
                                reported=s.reported[c].get(w) if c in s.reported else None,
                                q05=np.quantile(v, .05), q25=np.quantile(v, .25), median=np.median(v),
                                q75=np.quantile(v, .75), q95=np.quantile(v, .95)))
            hub += [(s.reference_date, s.forecast_date, 'wk inc confirmed cases', w, c, 'sample', k + 1, float(v[k])) for k in range(DRAWS)]
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    team = args.model_id
    sub = out / 'hub' / 'model-output' / team
    sub.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hub, columns=['reference_date', 'forecast_date', 'target', 'target_end_date', 'location', 'output_type', 'output_type_id',
                               'value']).to_csv(sub / f'{s.reference_date}-{team}.csv', index=False)
    (out / 'settings.json').write_text(json.dumps(dict(models=[f.stem for f in files], recipes=RECIPES,
                                                       nowcast=s.nowcast, train_until=s.train_until, release=s.release, last=s.last,
                                                       forecast_date=s.forecast_date, panel=s.problem.panel,
                                                       input_noise=float(models[0]['input_noise']) if 'input_noise' in models[0] else 0.,
                                                       reference_date=s.reference_date, draws=DRAWS), indent=2) + '\n')
    print(sub / f'{s.reference_date}-{team}.csv', len(hub), 'rows,', len(files), 'models')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['fit', 'merge'])
    parser.add_argument('--recipe', help='a name in RECIPES, or any name with --recipe-string')
    parser.add_argument('--recipe-string', help='full recipe (scenario string), for architecture searches; --recipe then only names the files')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45])
    parser.add_argument('--out', required=True)
    parser.add_argument('--hub', default='production/hubs/BDBV-Modeling-Hub')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--model-id', default='ACCIDDA-Chromantis')
    parser.add_argument('--release', default=RELEASE, help='hub target-data as_of the round is made from')
    parser.add_argument('--forecast-date', default=FORECAST_DATE, help='the day the model is run (sitreps posted by its end are used)')
    parser.add_argument('--panel', help='folder with panel.npz and locations.csv built from --release (default: the problem\'s panel)')
    parser.add_argument('--nowcast', choices=['sitrep', 'mix', 'pairs'], nargs='+', default=['sitrep'],
                        help='sitrep: half province trends fitted to the hub and the INSP sitreps, half release-pair draws; '
                             'mix: half national daily-delay trend, half release-pair (until the first 12 Dec submission); '
                             'pairs: release-pair only (until the 21 Nov round)')
    parser.add_argument('--bdbv-only', action='store_true', help='train on BDBV weeks only (no West Africa 2014-15, no Kivu 2018-20)')
    parser.add_argument('--train-behind', type=int, default=TRAIN_WEEKS_BEHIND, help='weeks between the last BDBV training week and the last data week')
    parser.add_argument('--recipe-extra', default='', help='key=value tokens appended to the recipe (later tokens win), for forecast-step tests')
    parser.add_argument('--input-noise', type=float, default=.5, help='strength of artificial nowcast noise in training (ebola_noise.py); 0 = none (the default until the 14 Nov resubmission)')
    parser.add_argument('--noise-bias', type=float, default=0., help='mean log shift lowering the newest training inputs (ebola_noise.py)')
    parser.add_argument('--noise-spread', action='store_true', help='draw each episode\'s noise strength uniformly in [0, 2 x --input-noise]')
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fit(args) if args.command == 'fit' else merge(args)


if __name__ == '__main__':
    main()

"""Does the current season's progress in other states predict a state's peak? (2026-12-07)

Follow-up of scripts/season_numbers.py. If a season is a few shared draws (size, timing), the states that peak first
reveal them for the states that peak later. Two weekly forecasters of log(value at t + h) - log(value at t), h = 1..4
(Hub horizons 0-3), each a gradient-boosted quantile regression (sklearn HistGradientBoostingRegressor, one fit per Hub
level and horizon, untuned: 200 iterations, depth 3, learning rate 0.05), trained on the library seasons:
  own     : the state's last 6 weeks relative to its value at t, its value at t and its running season maximum
            relative to its usual peak (median of its library-season peaks), weeks since that running maximum, calendar
  +season : own plus what the current season shows elsewhere up to t, from data available at t only:
            nation   -- share of states apparently past their peak (running maximum at least 3 weeks old and the
                        value now 0.2 log below it), median over states of running maximum minus usual peak (season
                        size so far), the same over the apparently-past states only, median weeks since running maximum
            region   -- the same four over the 8 nearest states (centroid distance)
Data and scoring as scripts/season_numbers.py: finalized values; NHSN flu admissions log(1 + count) with 2024-25 and
2025-26 held out in turn (library = the other three of 2022-23..2025-26); state ILINet log(ILI %), every season of
2010-11..2021-22 (2020-21 skipped) held out in turn. Reference weeks October-May. WIS on the log scale (23 levels),
bias = log(median) - log(truth), by the target week's phase (peak = within 2 weeks of the state's season maximum).

    .venv/bin/python scripts/season_structure.py   (in the Longleaf campaign folder)
"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, 'scripts')
from season_numbers import LEVELS, W, seasons_of  # noqa: E402

COORDS = json.load(open('src/chromantis/model/state_coordinates.json'))


def season_rows(y, dates, locs):
    """Per (season, location, reference week): own and current-season features, outcomes, target-week phase."""
    season, month, wk = seasons_of(dates)
    xy = np.array([COORDS.get(l.upper(), [np.nan, np.nan]) for l in locs])
    dist = np.nansum((xy[:, None] - xy[None]) ** 2, -1)
    near = np.argsort(dist, 1)[:, 1:9]
    rows = []
    for s in np.unique(season):
        idx = np.where(season == s)[0]
        v = y[idx]  # [T, L]
        ok = np.isnan(v).mean(0) <= .1
        if len(idx) < 40 or ok.sum() < 10:
            continue
        run = np.fmax.accumulate(np.nan_to_num(v, nan=-np.inf), 0)
        since = np.zeros_like(v)
        for i in range(1, len(idx)):
            since[i] = np.where(np.nan_to_num(v[i], nan=-np.inf) >= run[i], 0, since[i - 1] + 1)
        past = (since >= 3) & (v < run - .2)
        peak_i = np.where(ok, np.nanargmax(np.nan_to_num(v, nan=-np.inf), 0), -1)
        for i in range(W, len(idx)):
            if not (month[idx[i]] >= 10 or month[idx[i]] <= 5):
                continue
            for j, loc in enumerate(locs):
                if not ok[j] or np.isnan(v[i - W + 1:i + 1, j]).any():
                    continue
                fut = np.array([v[i + h, j] - v[i, j] if i + h < len(idx) else np.nan for h in range(1, 5)])
                rows.append(dict(season=s, location=loc, week=int(wk[idx[i]]), now=v[i, j], run=run[i, j],
                                 since=since[i, j], shape=v[i - W + 1:i + 1, j] - v[i, j], fut=fut,
                                 gap=np.arange(i + 1, i + 5) - peak_i[j], peak=v[peak_i[j], j],
                                 others=np.where(ok & (np.arange(len(locs)) != j))[0], near=near[j],
                                 i=i, s_run=run[i], s_since=since[i], s_past=past[i]))
    return pd.DataFrame(rows)


def features(d, usual, kind):
    u = d.location.map(usual).to_numpy()
    cal = ((d.week.to_numpy() - 31) % 52) / 4.
    f = [np.stack(d['shape']), np.c_[d.now - u, d.run - u, d.since, cal]]
    if kind == '+season':
        for group in ('others', 'near'):
            g = []
            for r in d.itertuples():
                m = getattr(r, group)
                ru = r.s_run[m] - np.array([usual.get(r_loc, np.nan) for r_loc in r.locs[m]])
                ru = np.where(np.isfinite(ru), ru, np.nan)  # states without data this season
                p = r.s_past[m]
                g.append([p.mean(), np.nanmedian(ru), np.nanmedian(ru[p]) if p.any() else np.nan, np.median(r.s_since[m])])
            f.append(np.array(g))
    return np.concatenate(f, 1)


def fit_predict(Xa, ya, Xb):
    def one(h, q):
        keep = np.isfinite(ya[:, h])
        m = HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=200, max_depth=3, learning_rate=.05,
                                          random_state=0).fit(Xa[keep], ya[keep, h])
        return m.predict(Xb)
    out = Parallel(n_jobs=-1)(delayed(one)(h, q) for h in range(4) for q in LEVELS)
    q = np.stack(out).reshape(4, len(LEVELS), -1).transpose(2, 0, 1)
    return np.sort(q, -1)  # [n, h, levels], quantiles made monotone


def score(te, q):
    fut, gap = np.stack(te['fut']), np.stack(te['gap'])
    lq, lt = te.now.to_numpy()[:, None, None] + q, (te.now.to_numpy()[:, None] + fut)[..., None]
    pin = np.where(lt >= lq, LEVELS * (lt - lq), (1 - LEVELS) * (lq - lt))
    r = pd.DataFrame(dict(season=np.repeat(te.season.to_numpy(), 4), h=np.tile(np.arange(4), len(te)), gap=gap.ravel(),
                          wis=2 * pin.mean(-1).ravel(), bias=(lq[..., 11] - lt[..., 0]).ravel(),
                          cov90=((lq[..., 3] <= lt[..., 0]) & (lt[..., 0] <= lq[..., 19])).ravel()))
    r = r[np.isfinite(fut.ravel())]
    r['phase'] = np.where(r.gap < -2, 'rising', np.where(r.gap <= 2, 'peak', 'falling'))
    return r


def run(name, d, locs, held_out):
    d = d.assign(locs=[np.array(locs)] * len(d))
    res = []
    for s in held_out:
        lib, te = d[d.season != s], d[d.season == s]
        peaks = lib.groupby(['location', 'season']).peak.first()
        usual_all = peaks.groupby('location').median().to_dict()
        # Library rows see usual peaks from the other library seasons only; held-out rows from all library seasons.
        usual_lib = {u: peaks.drop(u, level='season').groupby('location').median().to_dict() for u in lib.season.unique()}
        for kind in ('own', '+season'):
            Xa = np.concatenate([features(lib[lib.season == u], usual_lib[u], kind) for u in lib.season.unique()])
            ya = np.concatenate([np.stack(lib[lib.season == u]['fut']) for u in lib.season.unique()])
            res.append(score(te, fit_predict(Xa, ya, features(te, usual_all, kind))).assign(kind=kind))
        print(f'  {name}: {s} done', flush=True)
    r = pd.concat(res)
    print(f'\n== {name}: held out {held_out}; seasons equal; lower WIS is better')
    print(r.groupby(['kind', 'phase', 'season'])[['wis', 'bias', 'cov90']].mean().groupby(['kind', 'phase']).mean().round(3).to_string())
    print('All phases:')
    print(r.groupby(['kind', 'season'])[['wis', 'bias', 'cov90']].mean().groupby('kind').mean().round(4).to_string())
    print('Peak-window bias by horizon:')
    print(r[r.phase == 'peak'].pivot_table(index='kind', columns='h', values='bias').round(3).to_string())
    print('Peak-window WIS by held-out season:')
    print(r[r.phase == 'peak'].pivot_table(index='kind', columns='season', values='wis').round(3).to_string(), flush=True)
    return r


def main():
    z = np.load('data/processed/panel-coverage.npz')
    locs = [str(l) for l in z['locations']]
    keep = [i for i, l in enumerate(locs) if l != 'US']
    flu = z['targets'][:, keep, list(z['target_names']).index('nhsn_flu_admissions')]
    names = [locs[i] for i in keep]
    run('NHSN flu admissions, log(1 + count)', season_rows(np.log1p(flu), z['dates'], names), names,
        ['2024-2025', '2025-2026'])
    h = np.load('data/processed/historical_ili.npz')
    hl = [str(l) for l in h['locations']]
    states = [i for i, l in enumerate(hl) if l not in ('ny_minus', 'nyc', 'pr', 'vi')]
    d = season_rows(np.log(np.clip(h['values'][:, states], 1e-4, None) * 100), h['dates'], [hl[i] for i in states])
    d = d[d.season != '2020-2021']
    run('State ILINet, log(ILI %)', d, [hl[i] for i in states], sorted(d.season.unique()))


if __name__ == '__main__':
    main()

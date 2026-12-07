"""How predictable are a season's few numbers from the curve so far? (2026-12-07)

Idea (user, 7 Dec): a season is a few draws (peak timing and size, shared regionally and nationally) plus easy
trend-following once those are known, so a small encoder that infers them could fix the peak. This measures how early
the two numbers that matter at the peak are identifiable from data available at the reference week t, before any model:
  rise  = log(peak value) - log(value at t): how much higher the state's season will still go (0 once past the peak)
  wait  = weeks from t to the state's season peak (0 once past it)
Predictors (nearest-neighbour analogs from other seasons, k = 50, median of the analogs' outcomes; no training):
  clim        : calendar week only (no curve information)
  shape       : the state's last 6 weeks relative to its value at t
  shape+level : plus the state's value at t relative to its median season peak in the library seasons
  +US         : plus the national curve's last 6 weeks and level, defined the same way
  +calendar   : plus the calendar week
Data (finalized values, CDC seasons from epiweek 31): NHSN flu admissions 2022-23..2025-26, log(1 + count), each season
held out in turn with the other three as analog library; and state ILINet 2010-11..2021-22 (2020-21 skipped: no flu
season), log(ILI %), the same leave-one-season-out. Reference weeks October-May. Truth peak = the season maximum of
the finalized series. Scores: mean absolute error of rise (log units; 0.3 is a 35% error in the peak value) and of wait
(weeks), by true weeks to peak, lower is better.

Analog forecaster: the same analogs (+calendar features) also give a weekly forecast, value at t + h for h = 1..4 (Hub
horizons 0-3), as the analogs' changes over h weeks added to the value at t (23 Hub quantile levels of the k changes).
It is scored like the networks (scripts/flu_phase_check.py): WIS of log(1 + admissions), bias log(median) - log(truth),
by the target week's phase (peak = within 2 weeks of the state's season maximum), 2024-25 and 2025-26 held out. Unlike
the networks it reads finalized inputs, so compare it with the finalized-input fits (flu-st-fin).

    .venv/bin/python scripts/season_numbers.py --out output/season-numbers   (in the Longleaf campaign folder)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

W, K = 6, 50
LEVELS = np.array([.01, .025, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99])


def seasons_of(dates):
    d = pd.to_datetime(dates)
    wk = d.isocalendar().week.to_numpy()  # ISO week of Saturday-ending weeks matches the CDC epiweek closely enough
    start = np.where(wk >= 31, d.year, d.year - 1)
    return np.array([f'{y}-{y + 1}' for y in start]), d.month.to_numpy(), wk


def examples(y, dates, locs, us):
    """One row per (season, location, reference week): features and outcomes. y [T, L] on the log scale, us [T]."""
    season, month, wk = seasons_of(dates)
    rows = []
    for s in np.unique(season):
        idx = np.where(season == s)[0]
        if len(idx) < 40:
            continue
        for j, loc in enumerate(locs):
            v = y[idx, j]
            if np.isnan(v).mean() > .1:
                continue
            p = int(np.nanargmax(v))
            for i in range(W, len(idx)):
                if not (month[idx[i]] >= 10 or month[idx[i]] <= 5) or np.isnan(v[i - W + 1:i + 1]).any():
                    continue
                n = us[idx[i - W + 1:i + 1]]
                rows.append(dict(season=s, location=loc, week=int(wk[idx[i]]), to_peak=p - i, now=v[i], peak=v[p],
                                 us_now=us[idx[i]], us_peak=np.nanmax(us[idx]),
                                 rise=float(np.nanmax(v[i:]) - v[i]) if i <= p else 0., wait=max(p - i, 0),
                                 shape=v[i - W + 1:i + 1] - v[i], national=n - n[-1],
                                 fut=np.array([v[i + h] - v[i] if i + h < len(v) else np.nan for h in range(1, 5)]),
                                 gap=np.arange(i + 1, i + 5) - p))
    return pd.DataFrame(rows)


KINDS = ('clim', 'shape', 'shape+level', '+US', '+calendar')


def with_levels(d, library):
    """Value at t relative to the location's (and the nation's) median season peak over the library seasons only."""
    peaks = library.groupby(['location', 'season']).peak.first().groupby('location').median()
    us_peak = library.groupby('season').us_peak.first().median()
    return d.assign(level=d.now - d.location.map(peaks), us_level=d.us_now - us_peak)


def predict(train, test, kind):
    def feats(d):
        cal = ((d.week.to_numpy() - 31) % 52)[:, None] / 4.  # one unit = 4 calendar weeks
        if kind == 'clim':
            return cal
        f = [np.stack(d['shape'])]
        if kind != 'shape':
            f.append(d.level.to_numpy()[:, None])
        if kind in ('+US', '+calendar'):
            f += [np.stack(d['national']), d.us_level.to_numpy()[:, None]]
        if kind == '+calendar':
            f.append(cal)
        return np.concatenate(f, 1)
    a, b = feats(train), feats(test)
    out, fut = {}, np.stack(train['fut'])
    for start in range(0, len(b), 2000):
        dist = ((b[start:start + 2000, None, :] - a[None]) ** 2).sum(-1)
        nn = np.argpartition(dist, K, 1)[:, :K]
        for col in ('rise', 'wait'):
            out.setdefault(col, []).append(np.median(train[col].to_numpy()[nn], 1))
        out.setdefault('q', []).append(np.nanquantile(fut[nn], LEVELS, axis=1).transpose(1, 2, 0))  # [n, h, levels]
    return {c: np.concatenate(v) for c, v in out.items()}


def score_weekly(te, q):
    """Per (reference week, h): WIS, bias and coverage of the analog forecast of the value at t + h."""
    fut, gap = np.stack(te['fut']), np.stack(te['gap'])
    lq, lt = te.now.to_numpy()[:, None, None] + q, (te.now.to_numpy()[:, None] + fut)[..., None]
    pin = np.where(lt >= lq, LEVELS * (lt - lq), (1 - LEVELS) * (lq - lt))
    rows = pd.DataFrame(dict(season=np.repeat(te.season.to_numpy(), 4), h=np.tile(np.arange(4), len(te)),
                             gap=gap.ravel(), wis=2 * pin.mean(-1).ravel(), bias=(lq[..., 11] - lt[..., 0]).ravel(),
                             cov90=((lq[..., 3] <= lt[..., 0]) & (lt[..., 0] <= lq[..., 19])).ravel()))
    rows = rows[np.isfinite(fut.ravel())]
    rows['phase'] = np.where(rows.gap < -2, 'rising', np.where(rows.gap <= 2, 'peak', 'falling'))
    return rows


def run(name, d):
    res, weekly = [], []
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s].copy()
        # Library levels: each library row against its location's peaks in the other library seasons (leave its own
        # season out too), the held-out rows against all library seasons. The held-out season is never used.
        tr = pd.concat([with_levels(tr[tr.season == u], tr[tr.season != u]) for u in tr.season.unique()])
        te = with_levels(te, tr)
        for kind in KINDS:
            p = predict(tr, te, kind)
            if kind == '+calendar':
                weekly.append(score_weekly(te, p['q']))
            res.append(te.assign(kind=kind, p_rise=p['rise'], p_wait=p['wait'])[
                ['season', 'location', 'to_peak', 'rise', 'wait', 'kind', 'p_rise', 'p_wait']])
    r = pd.concat(res)
    r['e_rise'], r['e_wait'] = (r.p_rise - r.rise).abs(), (r.p_wait - r.wait).abs()
    r['b_rise'] = r.p_rise - r.rise
    r['phase'] = pd.cut(r.to_peak, [-99, -3, 0, 2, 4, 8, 99], labels=['>2 after', '0-2 after', '1-2 before', '3-4 before', '5-8 before', '>8 before'])
    print(f'\n== {name}: {d.season.nunique()} seasons, {d.location.nunique()} locations, {len(d)} reference weeks')
    print('Mean absolute error of the remaining rise (log units), by true weeks to the state peak; lower is better')
    print(r.pivot_table(index='phase', columns='kind', values='e_rise', observed=True).round(3).to_string())
    print('Mean signed error of the remaining rise (negative = predicted peak too low)')
    print(r.pivot_table(index='phase', columns='kind', values='b_rise', observed=True).round(3).to_string())
    print('Mean absolute error of the weeks to peak')
    print(r.pivot_table(index='phase', columns='kind', values='e_wait', observed=True).round(2).to_string())
    print('Typical true remaining rise (mean, log units) by phase:',
          r[r.kind == 'clim'].groupby('phase', observed=True).rise.mean().round(3).to_dict())
    w = pd.concat(weekly)
    w = w[w.season.isin(['2024-2025', '2025-2026'])] if w.season.isin(['2024-2025']).any() else w
    print(f'Analog weekly forecaster (+calendar analogs), seasons {sorted(w.season.unique())}, seasons equal:')
    print(w.groupby(['phase', 'season'])[['wis', 'bias', 'cov90']].mean().groupby('phase').mean().round(3).to_string())
    print('All phases:', w.groupby('season')[['wis', 'bias', 'cov90']].mean().mean().round(4).to_dict())
    print('Bias by phase and horizon:')
    print(w.pivot_table(index='phase', columns='h', values='bias').round(3).to_string())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    z = np.load('data/processed/panel-coverage.npz')
    locs = [str(l) for l in z['locations']]
    flu = z['targets'][:, :, list(z['target_names']).index('nhsn_flu_admissions')]
    us = np.log1p(flu[:, locs.index('US')])
    keep = [i for i, l in enumerate(locs) if l != 'US']
    adm = examples(np.log1p(flu[:, keep]), z['dates'], [locs[i] for i in keep], us)
    h = np.load('data/processed/historical_ili.npz')
    hl = [str(l) for l in h['locations']]
    states = [i for i, l in enumerate(hl) if l not in ('ny_minus', 'nyc', 'pr', 'vi')]
    ili = np.log(np.clip(h['values'][:, states], 1e-4, None) * 100)
    ili_us = np.nanmean(ili, 1)  # national ILI curve: mean of state log ILI (the archive has no US row)
    hist = examples(ili, h['dates'], [hl[i] for i in states], ili_us)
    hist = hist[hist.season != '2020-2021']
    out = [run('NHSN flu admissions, log(1 + count)', adm).assign(data='admissions'),
           run('State ILINet, log(ILI %)', hist).assign(data='ilinet')]
    # Transfer: admissions forecast from analogs that also include the ILINet seasons, ILI log changes rescaled by one
    # factor = ratio of the median season amplitude (peak minus the season's October minimum) of the two signals.
    amp = lambda d: (d.peak - d[d.week.between(40, 44)].groupby(['season', 'location']).now.transform('min')).median()
    f = amp(adm) / amp(hist)
    print(f'\nILINet rescaled by {f:.2f} (admissions / ILI season amplitude)')
    scaled = hist.assign(season='ili-' + hist.season, now=hist.now * f, peak=hist.peak * f, us_now=hist.us_now * f,
                         us_peak=hist.us_peak * f, rise=hist.rise * f, shape=hist['shape'] * f,
                         national=hist['national'] * f, fut=hist['fut'] * f)
    weekly = []
    for s in ('2024-2025', '2025-2026'):
        for lib_name, lib in (('admissions', adm[adm.season != s]), ('admissions+ILINet', pd.concat([adm[adm.season != s], scaled])),
                              ('ILINet only', scaled)):
            lib = pd.concat([with_levels(lib[lib.season == u], lib[lib.season != u]) for u in lib.season.unique()])
            te = with_levels(adm[adm.season == s], lib)
            weekly.append(score_weekly(te, predict(lib, te, '+calendar')['q']).assign(library=lib_name))
    w = pd.concat(weekly)
    print('Analog forecast of admissions (+calendar analogs), 2024-25 and 2025-26 equal: WIS / bias / 90% coverage by phase')
    print(w.groupby(['library', 'phase', 'season'])[['wis', 'bias', 'cov90']].mean().groupby(['library', 'phase']).mean().round(3).to_string())
    print(w.pivot_table(index=['library', 'phase'], columns='h', values='bias', aggfunc='mean').round(3).to_string())
    # Data scarcity or signal? ILINet analogs with a 3-season library (3 other seasons, rotating) against all 10 others.
    seasons = sorted(hist.season.unique())
    weekly = []
    for i, s in enumerate(seasons):
        others = [u for u in seasons if u != s]
        for n in (3, 10):
            for r in range(3 if n == 3 else 1):
                pick = [others[(i + r * 3 + j) % len(others)] for j in range(n)]
                lib = hist[hist.season.isin(pick)]
                lib = pd.concat([with_levels(lib[lib.season == u], lib[lib.season != u]) for u in lib.season.unique()])
                te = with_levels(hist[hist.season == s], lib)
                weekly.append(score_weekly(te, predict(lib, te, '+calendar')['q']).assign(library=f'{n} seasons'))
    w = pd.concat(weekly)
    print('\nILINet analog forecasts by library size (all 11 seasons held out in turn): WIS / bias / 90% coverage')
    print(w.groupby(['library', 'phase', 'season'])[['wis', 'bias', 'cov90']].mean().groupby(['library', 'phase']).mean().round(3).to_string())
    print(w.pivot_table(index=['library', 'phase'], columns='h', values='bias', aggfunc='mean').round(3).to_string())
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        pd.concat(out).to_csv(a.out / 'predictions.csv.gz', index=False)


if __name__ == '__main__':
    main()

"""Post-hoc widening of forecast intervals in the situations where the model is overconfident (2026-12-08).

At a state's season high and rising, masked candidate A's intervals are too narrow in every held-out season (2024-25 and
2025-26 too low, 2023-24 too high; scripts/flu_observable_bias.py, scripts/flu_peak_checks.py). The direction of the miss
is a season-level draw that four training seasons cannot teach, but its size may be: this widens the quantiles around the
median, only in a situation observable on the forecast date, by a factor fitted on the other held-out seasons.

Forecasts: the 24-seed equal mixture of masked candidate A (Bq.smp.ll1.nm10 + ref.B.nm10 + Ar.peak.nokinsa.nm10, seeds
44-67), main problem flu-st-mix-m24 (2024-25 and 2025-26 each held out in turn, trained on the other seasons of
2022-23..2025-26, inputs = archived Wednesday reports) and guard flu-st-mix-g24 (2023-24 held out, artificial reports).
Situation, from the admissions reported by the FluSight deadline of the forecast (panel asof_targets; finalized values
where nothing was archived): newest reported week within 0.05 log of the season high so far, up >= 0.1 log over 2 weeks,
>= 10 admissions ('high & rising'); variant 'at high' drops the growth requirement.
Widening: in log(1 + admissions), q' = median + f_h (q - median) for that situation's tasks, f_h per Hub horizon from a
grid 1..4, chosen to minimise mean WIS of that situation's tasks on the two other seasons (leave one season out; the
2023-24 guard counts as one season). Scores: states/DC WIS of log(1 + admissions), lower is better; primary = 2024-25 and
2025-26 equal; guard = 2023-24; peak window = target weeks within 2 weeks of the state's finalized season maximum.

    .venv/bin/python scripts/flu_situation_widening.py   (in the Longleaf campaign folder)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import load

E = Path('data/experiments')
GRID = np.round(np.arange(1, 4.01, .1), 2)
SOURCES = {'2024-2025': 'flu-st-mix-m24', '2025-2026': 'flu-st-mix-m24', '2023-2024': 'flu-st-mix-g24'}


def asof_curves(P):
    """{context end date: as-of log1p admissions [weeks, locations]} from each FluSight issuance's archive."""
    dates = P['dates'].astype('datetime64[D]')
    i = list(P['target_names']).index('nhsn_flu_admissions')
    out = {}
    for w, iss in enumerate(P['issuance_dates']):
        ce = int(np.searchsorted(dates, np.datetime64(str(iss)[:10]) - np.timedelta64(4, 'D'), 'right')) - 1
        a = P['asof_targets'][w][:, :, i]
        if np.isfinite(a[ce]).sum() > 10:
            out[str(dates[ce])] = (ce, np.log1p(np.maximum(a, 0)))
    return out


def load_season(season, P, curves):
    f = np.load(E / SOURCES[season] / 'A [24 seeds]-mixture' / f'eval_{season}' / 'corrected' / 'forecasts.npz')
    L = f['quantile_levels']
    q, y, m = f['quantiles'][..., 0, :], f['truth'][..., 0, :], f['mask'][..., 0, :]
    locs = [str(l) for l in f['locations']]
    st = [j for j, l in enumerate(locs) if l != 'US']
    dates = P['dates'].astype('datetime64[D]')
    fin = np.log1p(np.maximum(P['targets'][:, :, list(P['target_names']).index('nhsn_flu_admissions')], 0))
    ploc = [str(l) for l in P['locations']]
    cols = [ploc.index(locs[j]) for j in st]
    lq, lt = np.log1p(np.maximum(q[..., st], 0)), np.log1p(np.maximum(y[..., st], 0))
    td = f['target_dates'].astype('datetime64[D]')
    # season start: first October week of the season; finalized season peak per state over Oct-May target weeks
    s0 = np.searchsorted(dates, np.datetime64(f'{season[:4]}-09-01'))
    s1 = np.searchsorted(dates, np.datetime64(f'{season[5:]}-06-01'))
    peak = dates[s0 + np.nanargmax(np.where(np.isfinite(fin[s0:s1, cols]), fin[s0:s1, cols], -np.inf), 0)]
    rows = []
    for i, ce in enumerate(f['context_end']):
        month = int(ce[5:7])
        if 6 <= month <= 9:
            continue
        k, cur = curves.get(ce, (int(np.searchsorted(dates, np.datetime64(ce))), fin))
        c = cur[s0:k + 1, cols]
        now, before = c[-1], c[-3]
        high = (now >= np.nanmax(c, 0) - .05) & (now >= np.log1p(10))
        rising = high & (now - before >= .1)
        for h in range(lq.shape[2]):
            for j in range(len(st)):
                if not m[i, h, st[j]]:
                    continue
                rows.append(dict(season=season, i=i, h=h, loc=j, high=bool(high[j]), rising=bool(rising[j]),
                                 peak_window=abs(int((td[i, h] - peak[j]).astype(int))) <= 14, t=lt[i, h, j],
                                 q=lq[:, i, h, j]))
    d = pd.DataFrame(rows)
    return d, L


def wis(qs, t, L):
    return 2 * np.mean(np.where(t[:, None] >= qs, L * (t[:, None] - qs), (1 - L) * (qs - t[:, None])), 1)


def widen(d, f, L):
    qs = np.stack(d.q.values)
    med = qs[:, [11]]
    return med + f[:, None] * (qs - med)


def main():
    pd.set_option('display.width', 250)
    P = load('data/processed/panel-coverage.npz')
    curves = asof_curves(P)
    parts = [load_season(s, P, curves) for s in SOURCES]
    L = parts[0][1]
    d = pd.concat([p[0] for p in parts], ignore_index=True)
    qs = np.stack(d.q.values)
    d['wis0'] = wis(qs, d.t.values, L)
    print('Tasks by season and situation (as-of reports at the forecast):')
    print(d.groupby(['season', 'high', 'rising']).size().unstack(['high', 'rising']).to_string())
    for situation in ('rising', 'high'):
        sel = d[situation].values
        out = d.wis0.values.copy()
        chosen = {}
        for held in SOURCES:
            fs = np.ones(len(d))
            for h in range(4):
                train = sel & (d.season != held).values & (d.h == h).values
                sub = d[train]
                sq = np.stack(sub.q.values)
                score = [np.mean(wis(sq[:, [11]] + g * (sq - sq[:, [11]]), sub.t.values, L)) for g in GRID]
                fh = GRID[int(np.argmin(score))]
                chosen[(held, h)] = fh
                fs[(d.h == h).values] = fh
            apply = sel & (d.season == held).values
            out[apply] = wis(widen(d[apply], fs[apply], L), d.t.values[apply], L)
        d['wis1'] = out
        print(f'\n== Situation "{situation}": factors f_h chosen without the held-out season (rows: held-out season, columns: horizon)')
        print(pd.Series(chosen).unstack().to_string())
        qs1 = np.where(sel[:, None], np.nan, 0)  # coverage in the situation, before / after
        res = []
        for season in SOURCES:
            for name, mask in (('all tasks', np.ones(len(d), bool)), (f'situation {situation}', sel), ('peak window', d.peak_window.values)):
                k = mask & (d.season == season).values
                res.append(dict(season=season, tasks=name, n=int(k.sum()), before=d.wis0[k].mean(), after=d.wis1[k].mean()))
        r = pd.DataFrame(res)
        r['change %'] = 100 * (r.after / r.before - 1)
        print(r.round(4).to_string(index=False))
        prim = r[r.season.isin(['2024-2025', '2025-2026'])].groupby('tasks')[['before', 'after']].mean()
        prim['change %'] = 100 * (prim.after / prim.before - 1)
        print('Primary (2024-25 and 2025-26 equal):')
        print(prim.round(4).to_string())
        # coverage of the 90% interval in the situation, before and after
        for season in SOURCES:
            k = sel & (d.season == season).values
            sq = np.stack(d.q.values[k])
            fs = np.array([chosen[(season, h)] for h in d.h.values[k]])
            w = sq[:, [11]] + fs[:, None] * (sq - sq[:, [11]])
            t = d.t.values[k]
            print(f'  {season}: outside the 5-95% interval in the situation {np.mean((t < sq[:, 2]) | (t > sq[:, 20])):.3f} '
                  f'-> {np.mean((t < w[:, 2]) | (t > w[:, 20])):.3f} (calibrated 0.10)')


if __name__ == '__main__':
    main()

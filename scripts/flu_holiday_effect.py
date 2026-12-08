"""Is there a holiday burst in flu signals around Christmas, and in which signals and seasons? (2026-12-08)

Check 5 of scripts/flu_peak_checks.py found masked candidate A under-forecasting the Christmas target week by ~0.3 log
relative to the weeks around it in 2023-24, 2024-25 and 2025-26. Three seasons cannot separate a holiday effect from
peaks that happened to fall near Christmas, so this looks at every season and signal on file, finalized values only.

Statistic: for each state, season and week w, the holiday residual r(w) = y(w) - (y(w-2) + y(w+2)) / 2 with y the log of
the signal: how far the week sits above the straight line through the weeks two before and two after (a local trend
that does not use the adjacent weeks). A burst into Christmas then a New Year drop gives r > 0 at Christmas (week 0 =
the week ending Saturday that holds 25 December) and r < 0 one or two weeks later. Reported: median over states by week
from Christmas, per season, and as a reference the spread of the same statistic over October-April weeks more than 3
weeks from Christmas (typical size of r when nothing special happens).

Signals: NHSN flu admissions, ED flu share (NSSP), clinical lab positivity, FluSurv-NET rate, ILINet (panel, 2022+);
state ILINet 2010-11..2019-20 and 2022-23..2023-24 from data/processed/historical_ili.npz (ILI share of visits: holiday
changes in the number of non-flu visits move it too, so it measures care seeking as much as flu).

    .venv/bin/python scripts/flu_holiday_effect.py   (in the Longleaf campaign folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from season_numbers import seasons_of  # noqa: E402
from chromantis.dataset.build import load  # noqa: E402

PANEL = {'NHSN admissions': ('targets', 'nhsn_flu_admissions', 1.), 'ED share': ('targets', 'nssp_flu_proportion', None),
         'lab positivity': ('covariates', 'clinical_lab_flu_pct_positive', None),
         'FluSurv-NET': ('covariates', 'flusurv_flu_rate', None), 'ILINet (panel)': ('covariates', 'ilinet_ili', None)}
K = range(-4, 6)


def residuals(y, dates):
    """DataFrame of season, week from Christmas, location index, r and level for log series y [weeks, locations]."""
    season, month, _ = seasons_of(dates)
    d = dates.astype('datetime64[D]')
    year = d.astype('datetime64[Y]').astype(int) + 1970
    xmas = np.array([np.datetime64(f'{yy if m >= 7 else yy - 1}-12-25') for yy, m in zip(year, month)])
    k = (d - xmas).astype(int) // 7
    r = np.full_like(y, np.nan)
    r[2:-2] = y[2:-2] - (y[:-4] + y[4:]) / 2
    rows = []
    for t in range(len(d)):
        if not (month[t] >= 10 or month[t] <= 4):
            continue
        ok = np.isfinite(r[t])
        for l in np.flatnonzero(ok):
            rows.append((season[t], int(k[t]), l, r[t, l]))
    return pd.DataFrame(rows, columns=['season', 'k', 'loc', 'r'])


def report(name, df):
    df = df[df.groupby(['season', 'k'])['loc'].transform('size') >= 10]
    if df.empty:
        return
    other = df[(df.k < -3) | (df.k > 3)]
    tab = df[df.k.isin(K)].groupby(['season', 'k']).r.median().unstack('k')
    tab['typical |r| (median abs, other weeks)'] = other.groupby('season').r.apply(lambda v: v.abs().median())
    tab['states'] = df.groupby('season')['loc'].nunique()
    print(f'\n-- {name}: median over states of r(w), by week from Christmas (0 = week holding 25 Dec)')
    print(tab.round(3).to_string())
    pooled = tab[list(K)].agg(['mean', 'median'])
    pooled.loc['seasons with r > 0'] = (tab[list(K)] > 0).sum()
    print('Across seasons:')
    print(pooled.round(3).to_string())


def main():
    pd.set_option('display.width', 250)
    P = load('data/processed/panel-coverage.npz')
    dates = P['dates']
    locs = [str(l) for l in P['locations']]
    st = [i for i, l in enumerate(locs) if l != 'US']
    for name, (arr, col, floor) in PANEL.items():
        names = list(P['target_names'] if arr == 'targets' else P['covariate_names'])
        if col not in names:
            print(f'\n-- {name}: not in panel')
            continue
        x = P[arr][:, st, names.index(col)]
        x = np.where(np.isfinite(x), np.maximum(x, 0), np.nan)
        f = floor if floor is not None else .01 * np.nanmedian(x[x > 0])
        report(f'{name} (panel, finalized)', residuals(np.log(x + f), dates))
    h = np.load('data/processed/historical_ili.npz')
    hl = [str(l) for l in h['locations']]
    keep = [i for i, l in enumerate(hl) if l not in ('ny_minus', 'nyc', 'pr', 'vi')]
    x = h['values'][:, keep].astype(float)
    df = residuals(np.log(np.clip(x, 1e-4, None) * 100), h['dates'])
    report('state ILINet, historical file (ILI % of visits)', df[~df.season.isin(['2020-2021', '2021-2022'])])


if __name__ == '__main__':
    main()

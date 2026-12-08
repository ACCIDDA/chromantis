"""The turn model of scripts/flu_turn_signals.py applied to the current season, week by week (2026-12-07).

Fit once on the archived past seasons (as-of inputs, 2023-24..2025-26: every FluSight issuance where a state was at its
season high so far and rising, labelled with the finalized season peak), then applied to each 2026-27 issuance:
  p_turn : logistic regression on the admissions curve + calendar (the best group in the held-out test) = probability
           that the finalized season peak falls at most 2 weeks after the newest reported week
  rise   : ridge regression on the admissions curve + ED share (best for the remaining rise) = predicted log(peak) -
           log(newest value); implied_peak = newest count x exp(rise)
Both only for states at their season high and rising (>= 0.1 log in 2 weeks, >= 10 admissions); other states are
listed with their status. Levels are relative to the state's median finalized peak over 2022-23..2025-26.
Look only: nothing here selects a model on the current season.

    .venv/bin/python scripts/flu_turn_now.py PANEL OUTDIR   (in the Longleaf campaign folder)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from flu_turn_signals import COVARIATES, build, log_of, with_levels  # noqa: E402
from season_numbers import seasons_of  # noqa: E402
from chromantis.dataset.build import load  # noqa: E402

PAST = ['2022-2023', '2023-2024', '2024-2025', '2025-2026']
NOW = '2026-2027'
CURVE = ['adm_g1', 'adm_g2', 'adm_g4', 'adm_curv', 'adm_rise', 'adm_lvl']
TURN = CURVE + ['cal', 'xmas']
RISE = CURVE + ['ed_g1', 'ed_g2', 'ed_curv', 'ed_lvl']


def main(panel, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P = load(panel)
    locs = [str(l) for l in P['locations']]
    dates = P['dates']
    tn = list(P['target_names'])
    i_adm, i_ed = tn.index('nhsn_flu_admissions'), tn.index('nssp_flu_proportion')
    season = seasons_of(dates)[0]
    issues = []
    for w, iss in enumerate(P['issuance_dates']):
        ref = pd.Timestamp(iss) + pd.Timedelta(days=3)
        ce = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(iss) - pd.Timedelta(days=4), 'D'), 'right')) - 1
        s = seasons_of(np.array([np.datetime64(ref.date())]))[0][0]
        if not (ref.month >= 10 or ref.month <= 5) or s not in PAST + [NOW]:
            continue
        idx = np.where(season == s)[0]
        issues.append((w, ce, s, idx[0], idx[-1]))
    fin = np.log1p(P['targets'][:, :, i_adm])
    target = (lambda w: np.log1p(P['asof_targets'][w][:, :, i_adm]), fin)
    ed = P['targets'][:, :, i_ed]
    floor = .01 * np.nanmedian(ed[np.isfinite(ed) & (ed > 0)])
    signals = {'ed': (lambda w: log_of(P['asof_targets'][w][:, :, i_ed], floor), log_of(ed, floor))}
    d, peaks, totals, locs = build(target, signals, dates, issues, locs, floor=np.log1p(10))
    tr = pd.concat([with_levels(d[d.season == u], peaks, totals, locs, ['adm', 'ed'], PAST, [u])
                    for u in PAST if (d.season == u).any()])
    now = with_levels(d[d.season == NOW], peaks, totals, locs, ['adm', 'ed'], PAST, [])
    clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.5, max_iter=2000))
    reg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.))
    clf.fit(tr[TURN], tr.turn)
    reg.fit(tr[RISE], tr.remaining)
    print(f'Fit on {len(tr)} past events ({tr.season.value_counts().sort_index().to_dict()}), turn rate {tr.turn.mean():.2f}')
    now = now.assign(p_turn=clf.predict_proba(now[TURN])[:, 1], rise=reg.predict(now[RISE]))
    now['issuance'] = [str(P['issuance_dates'][w]) for w in now.w]
    now['newest_week'] = [str(dates[e]) for e in now.e]
    now['count'] = np.expm1(now.adm_x).round()
    now['growth_2wk_pct'] = (np.expm1(2 * now.adm_g2) * 100).round()
    now['implied_peak'] = (np.expm1(now.adm_x + now.rise)).round()
    now['lvl_vs_usual_peak_pct'] = (np.expm1(now.adm_lvl) * 100).round()
    cols = ['issuance', 'newest_week', 'location', 'count', 'growth_2wk_pct', 'lvl_vs_usual_peak_pct', 'p_turn',
            'rise', 'implied_peak']
    now = now[cols].sort_values(['issuance', 'p_turn'], ascending=[True, False])
    now.to_csv(out / 'turn-now.csv', index=False)

    # Status of every state at every 2026-27 issuance, including the ones that are not events.
    rows = []
    for w, ce, s, s0, s1 in issues:
        if s != NOW:
            continue
        A = target[0](w)
        for j, l in enumerate(locs):
            if l == 'US':
                continue
            a = A[s0:ce + 1, j]
            ok = np.where(np.isfinite(a))[0]
            if not len(ok):
                continue
            x, run = a[ok[-1]], np.nanmax(a)
            x2 = a[ok[-1] - 2] if ok[-1] >= 2 else np.nan
            st = ('below 10' if x < np.log1p(10) else 'at high, rising' if x >= run - .05 and x - x2 >= .1
                  else 'at high, flat' if x >= run - .05 else 'below its high')
            rows.append(dict(issuance=str(P['issuance_dates'][w]), location=l, status=st, count=round(np.expm1(x))))
    status = pd.DataFrame(rows)
    status.to_csv(out / 'turn-now-status.csv', index=False)
    print('\nStates by status at each 2026-27 issuance:')
    print(status.pivot_table(index='issuance', columns='status', values='location', aggfunc='count', fill_value=0).to_string())
    print('\nStates at their season high and rising: probability the peak comes within 2 weeks of the newest reported '
          'week (p_turn), predicted remaining rise to the peak (log; implied peak in admissions)')
    for iss, g in now.groupby('issuance'):
        print(f'\n-- issuance {iss} (newest reported week {g.newest_week.iloc[0]}): {len(g)} states, mean p_turn {g.p_turn.mean():.2f}')
        print(g.drop(columns=['issuance', 'newest_week']).round(2).to_string(index=False))

    # Figure: states x issuances, p_turn where at high and rising, status otherwise.
    iss_list = sorted(status.issuance.unique())
    states = sorted(status.location.unique())
    M = np.full((len(states), len(iss_list)), np.nan)
    for r in now.itertuples():
        M[states.index(r.location), iss_list.index(r.issuance)] = r.p_turn
    code = {'below 10': 0, 'below its high': 1, 'at high, flat': 2, 'at high, rising': 3}
    S = np.full(M.shape, np.nan)
    for r in status.itertuples():
        S[states.index(r.location), iss_list.index(r.issuance)] = code[r.status]
    fig, ax = plt.subplots(figsize=(1.0 + .55 * len(iss_list), 12))
    ax.imshow(np.where(np.isnan(M), S, np.nan), cmap=matplotlib.colors.ListedColormap(['#f2f2f2', '#cfd8e3', '#9aa5b1', '#ffffff']),
              vmin=0, vmax=3, aspect='auto')
    im = ax.imshow(M, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
    for i, j in zip(*np.where(np.isfinite(M))):
        ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6)
    ax.set_xticks(range(len(iss_list)), [i[5:] for i in iss_list], rotation=90, fontsize=8)
    ax.set_yticks(range(len(states)), states, fontsize=7)
    ax.set_xlabel('FluSight issuance (2026)')
    ax.set_title('2026-27: probability the state peaks within 2 weeks of the newest reported week\n'
                 '(colored = at season high and rising; light grey = under 10 admissions, blue-grey = below its high, '
                 'grey = at high, flat)', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.03, label='p(turn)')
    fig.tight_layout()
    fig.savefig(out / 'turn-now.png', dpi=130)


if __name__ == '__main__':
    main(*sys.argv[1:])

"""Can the turn at a state's flu peak be predicted at forecast time? (2026-12-07)

The networks' peak-window error flips sign by season (too low when growth keeps going, too high when it turns early).
Before building a continue/turn switch into the model, this asks whether any signal available on the forecast date
separates "the state peaks now" from "it keeps rising", beyond what the admissions curve alone shows.

Events: FluSight issuances (October-May reference dates, seasons 2022-23..2025-26) where a state's admissions, as
reported by that issuance's deadline (archived as-of values), are at their season high so far (within 0.05 log) and rose
by at least 0.1 log over the last two reported weeks, with at least 10 admissions in the newest week.
Label: turn = the finalized season maximum falls at most 2 weeks after the newest reported week (or before it);
keeps rising otherwise. Also the remaining rise, finalized season maximum minus the finalized newest-week value (log).

Every predictor is read from the issuance's as-of values, each series up to its own newest reported week:
  curve     (the reference): admissions growth over 1, 2 and 4 weeks, change in weekly growth, rise since the season
            minimum, newest value minus the state's usual season peak (median of the other non-held-out seasons)
  calendar  weeks since epiweek 31, weeks from Christmas
  burden    log of admissions summed since the season start minus log of the state's usual season total
  nation    share of other states apparently past their peak (season high at least 3 weeks old and 0.2 log below it),
            their median 2-week growth and growth change, the same over the 8 nearest states, national (US row) growth
  one group per covariate (ED share, lab positivity, ILINet, wastewater, FluSurv-NET, claims, hospital respiratory
            reporting, Kinsa): 1- and 2-week growth, growth change, newest value minus the usual season peak
Model: logistic regression (median imputation, standardized, L2 C=0.5) of turn on curve + one group, fit on the other
seasons, each season held out in turn. Scores on the held-out season: AUC (0.5 = no separation, 1 = perfect, within the
season), log-loss skill against the training base rate (higher is better, 0 = no better than the base rate, negative =
worse), mean predicted turn probability against the season's actual turn rate, and for the remaining rise a ridge
regression's mean absolute error (log units, lower is better).
Replication on state ILINet 2010-11..2021-22 (finalized values, no archive; 2020-21 skipped), same events on log(ILI %)
with at least 1 % ILI, groups curve, calendar, burden, nation.

    .venv/bin/python scripts/flu_turn_signals.py   (in the Longleaf campaign folder)
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, 'scripts')
from season_numbers import seasons_of  # noqa: E402
from chromantis.dataset.build import load  # noqa: E402

COORDS = json.load(open('src/chromantis/model/state_coordinates.json'))
COVARIATES = {'ed': ('targets', 'nssp_flu_proportion'), 'lab': ('covariates', 'clinical_lab_flu_pct_positive'),
              'ilinet': ('covariates', 'ilinet_ili'), 'ww': ('covariates', 'nwss_flu_wval_like'),
              'flusurv': ('covariates', 'flusurv_flu_rate'), 'claims_in': ('covariates', 'inpatient_flu'),
              'claims_out': ('covariates', 'outpatient_flu'), 'hosprep': ('covariates', 'hosprep_flu'),
              'kinsa': ('covariates_national', 'kinsa_ili')}


def log_of(x, floor):
    return np.log(np.where(np.isfinite(x), np.maximum(x, 0), np.nan) + floor)


def tail(S, s0, ce):
    """Newest finite week e <= ce (from the season start s0) per column of S [T, L], and the growth summaries there."""
    m = np.isfinite(S[s0:ce + 1])
    has = m.any(0)
    e = s0 + m.shape[0] - 1 - np.argmax(m[::-1], 0)
    cols = np.arange(S.shape[1])
    get = lambda k: np.where(has & (e - k >= 0), S[np.maximum(e - k, 0), cols], np.nan)
    x0, x1, x2, x4 = get(0), get(1), get(2), get(4)
    return dict(e=np.where(has, e, -1), x=x0, x2=x2, g1=x0 - x1, g2=(x0 - x2) / 2, g4=(x0 - x4) / 4,
                curv=(x0 - x1) - (x1 - x2), lag=np.where(has, ce - e, np.nan))


def build(target, signals, dates, issues, locs, floor, count=lambda x: np.expm1(x)):
    """target: (asof getter w -> [T, L], finalized [T, L]) on the log scale; signals: name -> same, columns = locs.
    issues: (w, ce, season, s0, s1). Returns the event rows and per-(signal, season) finalized peaks and totals."""
    get, F = target
    states = [j for j, l in enumerate(locs) if l != 'US']
    us = locs.index('US') if 'US' in locs else None
    xy = np.array([COORDS.get(l.upper(), [np.nan, np.nan]) for l in locs])
    near = np.argsort(np.nansum((xy[:, None] - xy[None]) ** 2, -1), 1)[:, 1:9]
    rows = []
    for w, ce, season, s0, s1 in issues:
        A = get(w)
        t = tail(A, s0, ce)
        run, since, smin, cum = (np.full(len(locs), np.nan) for _ in range(4))
        for j in states:
            if t['e'][j] < 0:
                continue
            a = A[s0:t['e'][j] + 1, j]
            run[j], smin[j] = np.nanmax(a), np.nanmin(a)
            since[j] = len(a) - 1 - np.nanargmax(np.where(np.isfinite(a), a, -np.inf))
            cum[j] = np.log1p(np.nansum(count(a)))
        past = (since >= 3) & (t['x'] < run - .2)
        g2 = t['g2']
        sig = {n: tail(g(w), s0, ce) for n, (g, _) in signals.items()}
        day = pd.Timestamp(str(dates[ce]))
        xmas = (day - pd.Timestamp(year=day.year if day.month >= 8 else day.year - 1, month=12, day=25)).days / 7
        for j in states:
            x = t['x'][j]
            if not (np.isfinite(x) and x >= run[j] - .05 and x - t['x2'][j] >= .1 and x >= floor):
                continue
            e = t['e'][j]
            f = F[s0:s1 + 1, j]
            if np.isnan(f).mean() > .1:
                continue
            p = s0 + int(np.nanargmax(f))
            others = np.array([k for k in states if k != j])
            r = dict(season=season, location=locs[j], w=w, e=e, turn=int(p <= e + 2),
                     remaining=float(np.nanmax(F[e:s1 + 1, j]) - F[e, j]),
                     adm_g1=t['g1'][j], adm_g2=g2[j], adm_g4=t['g4'][j], adm_curv=t['curv'][j],
                     adm_rise=x - smin[j], adm_x=x, cum=cum[j],
                     cal=(day.isocalendar().week - 31) % 52, xmas=np.clip(xmas, -8, 8),
                     nat_past=np.nanmean(past[others]), nat_g2=np.nanmedian(g2[others]),
                     nat_curv=np.nanmedian(t['curv'][others]),
                     reg_past=np.nanmean(past[near[j]]), reg_g2=np.nanmedian(g2[near[j]]))
            if us is not None:
                r.update(us_g1=t['g1'][us], us_g2=g2[us], us_curv=t['curv'][us])
            for n, s in sig.items():
                k = 0 if s['x'].shape[0] == 1 else j
                r.update({f'{n}_g1': s['g1'][k], f'{n}_g2': s['g2'][k], f'{n}_curv': s['curv'][k],
                          f'{n}_x': s['x'][k], f'{n}_lag': s['lag'][k],
                          f'{n}_same': float(s['x'][k] == signals[n][1][s['e'][k], k]) if s['e'][k] >= 0 else np.nan})
            rows.append(r)
    season = seasons_of(dates)[0]
    peaks, totals = {}, {}
    for n, (_, fin) in {'adm': target, **signals}.items():
        for s in np.unique(season):
            idx = season == s
            with np.errstate(all='ignore'):
                peaks[n, s] = np.nanmax(np.where(np.isfinite(fin[idx]), fin[idx], -np.inf), 0)
            if n == 'adm':
                totals[s] = np.log1p(np.nansum(count(fin[idx]), 0))
    return pd.DataFrame(rows), peaks, totals, list(locs)


def with_levels(d, peaks, totals, locs, names, seasons, exclude):
    """Newest values relative to the usual season peak (and season total) over `seasons` not in `exclude`."""
    d = d.copy()
    lib = [s for s in seasons if s not in exclude]
    j = np.array([locs.index(l) for l in d.location])
    for n in names:
        usual = np.nanmedian(np.stack([peaks[n, s] for s in lib]), 0)
        usual = np.where(np.isfinite(usual), usual, np.nan)
        k = np.zeros_like(j) if usual.shape[0] == 1 else j
        d[f'{n}_lvl'] = d[f'{n}_x'] - usual[k]
    d['burden'] = d.cum - np.nanmedian(np.stack([totals[s] for s in lib]), 0)[j]
    return d


def evaluate(d, peaks, totals, locs, groups, names):
    out = []
    seasons = sorted(d.season.unique())
    for s in seasons:
        lib_seasons = [u for u in seasons if u != s]
        tr = pd.concat([with_levels(d[d.season == u], peaks, totals, locs, names, seasons, [u, s]) for u in lib_seasons])
        te = with_levels(d[d.season == s], peaks, totals, locs, names, seasons, [s])
        base_rate = tr.turn.mean()
        for g, cols in groups.items():
            cols = [c for c in cols if c in tr and tr[c].notna().any()]
            clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.5, max_iter=2000))
            p = clf.fit(tr[cols], tr.turn).predict_proba(te[cols])[:, 1]
            reg = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.))
            rise = reg.fit(tr[cols], tr.remaining).predict(te[cols])
            both = te.turn.nunique() == 2
            out.append(dict(group=g, season=s, n=len(te), turn_rate=te.turn.mean(), mean_p=p.mean(),
                            auc=roc_auc_score(te.turn, p) if both else np.nan,
                            ll_skill=1 - log_loss(te.turn, p, labels=[0, 1]) / log_loss(te.turn, np.full(len(te), base_rate), labels=[0, 1]),
                            rise_mae=np.abs(rise - te.remaining).mean(), rise_bias=(rise - te.remaining).mean()))
    return pd.DataFrame(out)


def report(name, r, ref='curve'):
    print(f'\n== {name}')
    print('Events and turn rate by season:', r[r.group == ref].set_index('season')[['n', 'turn_rate']].round(2).to_dict('index'))
    print('AUC of turn (within the held-out season; 0.5 = no separation, higher is better):')
    a = r.pivot(index='group', columns='season', values='auc')
    a['mean'] = a.mean(1)
    a['d_vs_curve'] = a['mean'] - a.loc[ref, 'mean']
    a['seasons_up'] = (r.pivot(index='group', columns='season', values='auc').sub(a.loc[ref, r.season.unique()]) > 0).sum(1)
    print(a.round(3).sort_values('mean', ascending=False).to_string())
    print('Log-loss skill vs the training base rate (higher is better, 0 = base rate):')
    b = r.pivot(index='group', columns='season', values='ll_skill')
    b['mean'] = b.mean(1)
    print(b.round(3).sort_values('mean', ascending=False).to_string())
    print('Mean predicted turn probability (the actual turn rate is in the first line):')
    print(r.pivot(index='group', columns='season', values='mean_p').round(2).to_string())
    print('Remaining rise: mean absolute error (log units, lower is better) / mean signed error (negative = too low):')
    c = r.pivot(index='group', columns='season', values='rise_mae')
    c['mean'] = c.mean(1)
    c['bias_mean'] = r.pivot(index='group', columns='season', values='rise_bias').mean(1)
    print(c.round(3).sort_values('mean').to_string(), flush=True)


def main():
    P = load('data/processed/panel-coverage.npz')
    locs = [str(l) for l in P['locations']]
    dates = P['dates']
    names = {'targets': list(P['target_names']), 'covariates': list(P['covariate_names']),
             'covariates_national': list(P['covariate_national_names'])}
    i_adm = names['targets'].index('nhsn_flu_admissions')
    season, _, _ = seasons_of(dates)
    issues = []
    for w, iss in enumerate(P['issuance_dates']):
        ref = pd.Timestamp(iss) + pd.Timedelta(days=3)
        ce = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(iss) - pd.Timedelta(days=4), 'D'), 'right')) - 1
        s = seasons_of(np.array([np.datetime64(ref.date())]))[0][0]
        if not (ref.month >= 10 or ref.month <= 5) or s not in ('2022-2023', '2023-2024', '2024-2025', '2025-2026'):
            continue
        idx = np.where(season == s)[0]
        issues.append((w, ce, s, idx[0], idx[-1]))
    curve = ['adm_g1', 'adm_g2', 'adm_g4', 'adm_curv', 'adm_rise', 'adm_lvl']
    groups = {'curve': curve, '+calendar': curve + ['cal', 'xmas'], '+burden': curve + ['burden'],
              '+nation': curve + ['nat_past', 'nat_g2', 'nat_curv', 'reg_past', 'reg_g2', 'us_g1', 'us_g2', 'us_curv']}
    for n in COVARIATES:
        groups['+' + n] = curve + [f'{n}_g1', f'{n}_g2', f'{n}_curv', f'{n}_lvl']
    groups['+calendar+all'] = sorted({c for v in groups.values() for c in v})
    groups['+calendar+burden+nation'] = groups['+calendar'] + ['burden'] + groups['+nation'][len(curve):]
    groups['+calendar+claims_out+lab'] = groups['+calendar'] + groups['+claims_out'][len(curve):] + groups['+lab'][len(curve):]
    for mode in ('as-of', 'finalized'):
        asof = mode == 'as-of'
        fin_adm = np.log1p(P['targets'][:, :, i_adm])
        target = ((lambda w: np.log1p(P['asof_targets'][w][:, :, i_adm])) if asof else (lambda w: fin_adm), fin_adm)
        signals = {}
        for n, (arr, col) in COVARIATES.items():
            c = names[arr].index(col)
            fin = P[arr][..., c:c + 1] if arr == 'covariates_national' else P[arr][:, :, c]
            floor = .01 * np.nanmedian(fin[np.isfinite(fin) & (fin > 0)])
            pick = (lambda a, c=c: a[..., c:c + 1]) if arr == 'covariates_national' else (lambda a, c=c: a[:, :, c])
            lf = log_of(fin, floor)
            get = (lambda w, arr=arr, pick=pick, floor=floor: log_of(pick(P['asof_' + arr][w]), floor)) if asof else (lambda w, lf=lf: lf)
            signals[n] = (get, lf)
        d, peaks, totals, locs_ = build(target, signals, dates, issues, locs, floor=np.log1p(10))
        if asof:
            print('As-of check per covariate over the events: median weeks between the issuance context end and the '
                  'newest reported week, share of newest values already equal to the finalized value, share of events '
                  'with the covariate present (0 = no archive before 2026):')
            print(pd.DataFrame({n: dict(lag=d[f'{n}_lag'].median(), same=d[f'{n}_same'].mean(), present=d[f'{n}_x'].notna().mean())
                                for n in COVARIATES}).T.round(2).to_string())
        r = evaluate(d, peaks, totals, locs_, groups, ['adm', *COVARIATES])
        report(f'NHSN flu admissions, {mode} inputs (admissions and covariates), each season held out' +
               ('' if asof else ' -- HINDSIGHT: finalized values were not available on the forecast date'), r)

    h = np.load('data/processed/historical_ili.npz')
    hl = [str(l) for l in h['locations']]
    st = [i for i, l in enumerate(hl) if l not in ('ny_minus', 'nyc', 'pr', 'vi')]
    ili = np.log(np.clip(h['values'][:, st], 1e-4, None) * 100)
    hdates = h['dates']
    hs, hm, _ = seasons_of(hdates)
    issues = []
    for t in range(len(hdates)):
        if hs[t] == '2020-2021' or not (hm[t] >= 10 or hm[t] <= 5) or hs[t] < '2010-2011' or hs[t] > '2021-2022':
            continue
        idx = np.where(hs == hs[t])[0]
        if len(idx) >= 40:
            issues.append((t, t, hs[t], idx[0], idx[-1]))
    d, peaks, totals, hlocs = build((lambda w: ili, ili), {}, hdates, issues, [hl[i] for i in st], floor=0.,
                                    count=np.exp)
    g = {k: v for k, v in groups.items() if k in ('curve', '+calendar', '+burden', '+nation', '+calendar+burden+nation')}
    report('State ILINet 2010-11..2021-22, finalized values, each season held out',
           evaluate(d, peaks, totals, hlocs, g, ['adm']))


if __name__ == '__main__':
    main()

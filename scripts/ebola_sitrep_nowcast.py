"""Nowcast of BDBV weekly confirmed cases by province that also uses the INSP daily situation reports,
and a backtest against the nowcasts already in use.

What the sitreps add. The INSP posts each reporting day's cumulative confirmed cases per province 1-2
days later (`insp_sitreps.py`). At a round's forecast date (two days after the hub release) they reach
only 0-2 reporting days past the hub's data cutoff, so they bring few new cases. What they do bring is
a count by reporting day that is complete up to its last day, for every province, while the hub's
newest onset weeks are 15-55% reported. Cases reported over the last four weeks have onsets spread
over the last eight, so these counts pin down the recent onset trend in each province, which the hub
shows only through its most truncated weeks.

Model, per province (`ProvinceTrend`). Final daily onsets over the last TREND_DAYS days follow a
log-linear trend mu_d = exp(b0 + b1 t). Two likelihoods share it:
- hub: cases with an observed onset on day d at the release, c_d ~ NB(mu_d F(C - d - L), k), as the
  'trend' formulation of `ebola_daily_nowcast.py` (F the province's onset-to-report delay CDF, C the
  hub cutoff, L the hub's entry lag);
- sitreps: confirmed cases reported in each of the last BLOCKS weeks up to the last sitrep online,
  r_b ~ NB(s * sum_d N_d [F(end_b - d) - F(start_b - d)], KB), with N_d = mu_d inside the trend window
  and the hub count corrected for completeness before it. s is the ratio of sitrep reports to this
  expectation over the four weeks before (CALIB, all onsets there nearly complete at the release);
  it absorbs the cases without onset date, which the sitreps count and c_d leaves out, and the
  difference between the two counts (the hub total ran 300 below the sitrep total in October and
  160 above it in December). With scale='free', s is fitted with the trend instead, so the sitreps
  shape the trend but do not set its level; with sitreps=False the province trend uses the hub only.
Draws as in the 'trend' formulation: trend parameters from their Laplace approximation, each day's
final count from its gamma posterior given c_d, its unreported part Poisson, the delay shifted and
stretched per draw (TAU, SIGMA). A province's cases still to come are shared among its health zones as
in `ebola_daily_nowcast.py`. Provinces with fewer than MIN_CASES hub cases in the trend window keep the
uniform-days completeness of that file.

Backtest. Each origin is a hub release with an archived delay file; the sitreps are those uploaded
before the round's forecast date (release + 2 days), each reporting day at its latest upload by then.
The five newest onset weeks at the origin are scored against the latest release.

    .venv/bin/python scripts/ebola_sitrep_nowcast.py     # -> data/ebola/sitrep-nowcast-backtest/
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from ebola_daily_nowcast import (MIN_ROWS, SIGMA, TAU, WINDOW, DailyNowcast, completeness, daily, entry_lag,
                                 fit_delay, nb_loglik, shifted, week_days, wis)
from ebola_nowcast import HUB, Nowcast, lag

SITREPS = Path('data/ebola/insp-sitreps.csv')
TREND_DAYS = 35   # onset days the trend covers
BLOCKS = 4        # weekly blocks of sitrep reports in the fit, ending at the last sitrep online
CALIB = 4         # weeks of sitrep reports before those blocks that set the scale s
KB = 50.          # negative-binomial size of a weekly sitrep block (sd 14% at 400 reports)
MIN_CASES = 20
LAG_GRID = np.arange(0, 10.01, .5)   # days; with fit_lag the hub's entry lag is fitted per province and release
DEFAULT_LEAD = 2  # days from release to forecast date


@lru_cache
def sitreps():
    s = pd.read_csv(SITREPS)
    s = s[(s.level == 'province') & (s.indicator == 'cum_cases')]
    return s.assign(report_date=pd.to_datetime(s.report_date), uploaded=pd.to_datetime(s.uploaded))


def sitrep_cum(province, available):
    """Cumulative confirmed cases by reporting day for a province, from sitreps uploaded before `available`."""
    s = sitreps()
    s = s[(s.location == province) & (s.uploaded < available)].sort_values('uploaded')
    return s.groupby('report_date').value.last().sort_index()


def onset_days(release, hub, province, C):
    """Hub counts by onset day (observed onsets), province, every day up to C."""
    c = daily(release, hub, province)
    return c.reindex(pd.date_range(c.index.min() if len(c) else C, C), fill_value=0).astype(float)


class ProvinceTrend(DailyNowcast):
    """Release-pair zone shares (alpha, eps, phi) with each province's cases still to come from a
    log-linear onset trend fitted to the hub's truncated onset days and, optionally, the sitreps."""

    def __init__(self, base, hub=HUB, sitreps=True, scale='calib', kb=KB, lead=DEFAULT_LEAD, trend_days=TREND_DAYS,
                 fit_lag=False, mix=0., **kw):
        super().__init__(base, hub, days='trend', by='province', mix=mix, **kw)
        self.use_sitreps, self.scale, self.kb, self.lead, self.trend_days = sitreps, scale, kb, lead, trend_days
        self.fit_lag = fit_lag
        self.fits = {}

    def fit_province(self, release, p, F, L, C):
        """Trend estimate, Laplace covariance of (b0, b1) and NB size k for one province."""
        c_all = onset_days(release, self.hub, p, C)
        tdays = pd.date_range(C - pd.Timedelta(days=self.trend_days - 1), C)
        age = np.array([(C - d).days for d in tdays])
        cnt = c_all.reindex(tdays, fill_value=0).values
        tt = -age / 7.
        terms = []
        if self.use_sitreps:
            cum = sitrep_cum(p, pd.Timestamp(release) + pd.Timedelta(days=self.lead))
            if len(cum) and cum.index.max() >= C - pd.Timedelta(days=3):
                T = cum.index.max()
                ends = [T - pd.Timedelta(weeks=b) for b in range(BLOCKS + CALIB + 1)][::-1]
                ends = [cum.index[cum.index <= e].max() for e in ends]   # the last sitrep on or before each block end
                obs = np.diff(cum.loc[ends].values).clip(min=0)
                # onset days that can be reported in those blocks, and their delay weights per block
                d0 = ends[0] - pd.Timedelta(days=len(F) - 1)
                odays = pd.date_range(d0, T)
                W = np.array([[shifted(F, (b - d).days) - shifted(F, (a - d).days) if d <= b else 0. for d in odays]
                              for a, b in zip(ends, ends[1:])])          # [block, onset day]
                old = c_all.reindex(odays, fill_value=0).values / np.maximum(shifted(F, [(C - d).days for d in odays], L), .05)
                inwin = np.array([d >= tdays[0] for d in odays])
                twin = np.array([(d - C).days / 7. for d in odays])         # trend time, also after C
                s0 = obs[:CALIB].sum() / max((W[:CALIB] @ old).sum(), 1.)
                terms = (obs[CALIB:], W[CALIB:], old, inwin, twin, s0)
        def unpack(x):
            return x[0], x[1], np.exp(x[2]), (np.exp(x[3]) if self.scale == 'free' and terms else terms[5] if terms else 1.)

        def loss(x, lg):
            b0, b1, k, s = unpack(x)
            Fh = np.maximum(shifted(F, age, lg), .01)
            ll = nb_loglik(cnt, np.exp(b0 + b1 * tt) * Fh, k).sum()
            if terms:
                r, W, old, inwin, twin, _ = terms
                N = np.where(inwin, np.exp(b0 + b1 * twin), old)
                ll += nb_loglik(r, np.maximum(s * (W @ N), 1e-6), self.kb).sum()
            return -ll
        x0 = [np.log(max(cnt[age > 14].mean(), 1.)), 0., np.log(5.)]
        if self.scale == 'free' and terms:
            x0.append(np.log(terms[5]))
        # entry lag: the hub's (from past release pairs), or profiled on a grid when fitted to the sitreps
        fits = [(minimize(loss, x0, args=(lg,), method='BFGS'), lg) for lg in (LAG_GRID if self.fit_lag and terms else [L])]
        r, lg = min(fits, key=lambda f: f[0].fun)
        _, _, k, s = unpack(r.x)
        self.fits[(release, p)] = dict(b0=r.x[0], slope_per_week=r.x[1], k=k, s=s, entry_lag=lg,
                                       sitrep_blocks=terms[0].tolist() if terms else None)
        return r.x[:2], np.atleast_2d(r.hess_inv)[:2, :2], k, tdays, age, cnt, tt, lg

    def daily_sample(self, release, weeks, draws, seed=1000):
        groups, C = self.groups(release)
        L = entry_lag(release, self.hub, self.window, self.lag_pairs) if self.lag_days is None else self.lag_days
        zones = self.base.zones
        provinces = sorted({z.rsplit('-', 1)[0] for z in zones})
        R = self.base.rel[release].reindex(columns=zones, fill_value=0)
        all_weeks = list(R.index)
        imp = self.base.imp[release].reindex(index=all_weeks, columns=zones, fill_value=0)
        old = [w for w in all_weeks if 5 <= lag(release, w) <= 12]
        m = imp.loc[old].values.sum() / R.loc[old].values.sum()
        a, e, phi = self.base.params['alpha'], self.base.params['eps'], self.base.params['phi']
        fits = {}
        for p, (gi, F, cd) in zip(provinces, groups):
            if cd.reindex(pd.date_range(C - pd.Timedelta(days=self.trend_days - 1), C), fill_value=0).sum() >= MIN_CASES:
                fits[p] = self.fit_province(release, p, F, L, C)
        out = np.empty((draws, len(weeks), len(zones)))
        for d in range(draws):
            rng = np.random.default_rng(seed + d)
            shift, stretch = max(0., L + self.tau * rng.standard_normal()), np.exp(self.sig * rng.standard_normal())
            remaining = np.zeros((len(weeks), len(provinces)))
            for g, (p, (gi, F, cd)) in enumerate(zip(provinces, groups)):
                if p in fits:
                    x, cov, k, tdays, age, cnt, tt, lg = fits[p]
                    b = rng.multivariate_normal(x, cov)
                    mu = np.exp(b[0] + b[1] * tt)
                    Fd = shifted(F, age, shift + lg - L, stretch).clip(0, 1)
                    U = pd.Series(rng.poisson(rng.gamma(k + cnt, 1 / (k / mu + Fd)) * (1 - Fd)), index=tdays)
                    remaining[:, g] = [U.reindex(week_days(w, C), fill_value=0).sum() for w in weeks]
                else:
                    for j, w in enumerate(weeks):
                        Fw = completeness(F, C, [w], shift, stretch)[0]
                        remaining[j, g] = rng.poisson(R.loc[w].values[gi].sum() * (1 - Fw) / Fw)
            for j, w in enumerate(weeks):
                i = all_weeks.index(w)
                c = R.loc[w].values.astype(float)
                level = R.iloc[max(0, i - 3):i].mean(0).values if i else 0 * c
                bz = a * c + (1 - a) * level + e
                added = np.zeros_like(c)
                for g, (gi, _, _) in enumerate(groups):
                    added[gi] = rng.multinomial(int(remaining[j, g]), bz[gi] / bz[gi].sum())
                out[d, j] = c + added + imp.loc[w].values + rng.poisson(m * added)
        return out


VARIANTS = {
    'A release pairs': lambda b: b,
    'F daily trend, national (half of the submission)': lambda b: DailyNowcast(b, days='trend'),
    'I half F, half A (the submission nowcast)': lambda b: DailyNowcast(b, days='trend', mix=.5),
    'P province trends, hub only': lambda b: ProvinceTrend(b, sitreps=False),
    'S province trends + sitreps, scale calibrated': lambda b: ProvinceTrend(b),
    'T province trends + sitreps, scale fitted': lambda b: ProvinceTrend(b, scale='free'),
    'U as S, sitrep blocks looser (size 15)': lambda b: ProvinceTrend(b, kb=15.),
    'V half S, half A': lambda b: ProvinceTrend(b, mix=.5),
    'W as S, hub entry lag fitted to the sitreps': lambda b: ProvinceTrend(b, fit_lag=True),
    'X half W, half A': lambda b: ProvinceTrend(b, fit_lag=True, mix=.5),
}
ORIGINS = ('2026-10-24', '2026-11-01', '2026-11-08', '2026-11-15', '2026-11-22', '2026-11-29')


def backtest(origins=ORIGINS, variants=VARIANTS, draws=200, hub=HUB):
    t = pd.read_csv(Path(hub) / 'target-data/time-series.csv')
    latest = t.as_of.max()
    truth = t[t.as_of == latest].pivot(index='target_end_date', columns='location', values='observation')
    zones = sorted(t[(t.location.str.count('-') == 2) & (t.observation > 0)].location.unique())
    provinces = sorted({z.rsplit('-', 1)[0] for z in zones})
    P = np.array([[z.rsplit('-', 1)[0] == p for z in zones] for p in provinces], float).T   # zone -> province
    rows, fits = [], []
    for r in origins:
        weeks = [w for w in sorted(truth.index) if 0 <= lag(r, w) <= 4 and pd.Timestamp(w) <= pd.Timestamp(r)]
        base = Nowcast(zones, hub, until=r)
        for name, make in variants.items():
            model = make(base)
            s = model.sample(r, weeks, draws)
            prov = s @ P
            yz = truth.loc[weeks].reindex(columns=zones).fillna(0).values
            yp = truth.loc[weeks].reindex(columns=provinces).fillna(0).values
            zw = wis(s.reshape(draws, -1), yz.ravel()).reshape(len(weeks), -1)
            pw = wis(prov.reshape(draws, -1), yp.ravel()).reshape(len(weeks), -1)
            for j, w in enumerate(weeks):
                nat = s[:, j].sum(1)
                q5, q50, q95 = np.quantile(nat, [.05, .5, .95])
                y = truth.loc[w, 'CD']
                row = dict(origin=r, week=w, lag=lag(r, w), model=name, truth=y, median=q50, q05=q5, q95=q95,
                           national_wis=wis(nat[:, None], np.array([y]))[0], province_wis=pw[j].mean(), zone_wis=zw[j].mean())
                for i, p in enumerate(provinces):
                    row[f'{p}_median'], row[f'{p}_truth'] = np.median(prov[:, j, i]), yp[j, i]
                rows.append(row)
            if isinstance(model, ProvinceTrend):
                fits += [dict(origin=r, model=name, province=p, **f) for (rr, p), f in model.fits.items()]
            print(r, name, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(fits), latest


def plot(d, path, models=('I half F, half A (the submission nowcast)', 'X half W, half A')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = pd.read_csv(HUB / 'target-data/time-series.csv')
    origins = sorted(d.origin.unique())
    cols = [('CD', 'DRC'), ('CD-IT', 'Ituri'), ('CD-NK', 'Nord-Kivu')]
    colors = ['#2a78d6', '#eb6834']
    fig, axes = plt.subplots(len(origins), 3, figsize=(13, 2.6 * len(origins)), sharex='row')
    for i, r in enumerate(origins):
        g = d[d.origin == r]
        seen = t[t.as_of == r].pivot(index='target_end_date', columns='location', values='observation')
        for j, (loc, name) in enumerate(cols):
            ax = axes[i, j]
            w = pd.to_datetime(sorted(g.week.unique()))
            truth = g.groupby('week').truth.first() if loc == 'CD' else g.groupby('week')[f'{loc}_truth'].first()
            ax.plot(w, truth.values, color='#0b0b0b', marker='o', ms=3.5, lw=1.4, label=f'Reported in the {d.attrs.get("latest", "latest")} release')
            ax.plot(w, seen.reindex(sorted(g.week.unique()))[loc].values, color='#52514e', ls='--', marker='o', ms=3, mfc='white', lw=1,
                    label='Reported at the origin release')
            for c, m in zip(colors, models):
                h = g[g.model == m].sort_values('week')
                ax.plot(w, h['median' if loc == 'CD' else f'{loc}_median'].values, color=c, lw=2, label=f'{m}: median')
                if loc == 'CD':
                    ax.fill_between(w, h.q05, h.q95, color=c, alpha=.15, lw=0, label=f'{m}: 90% interval')
            ax.set_title(f'{name}, origin release {r}', loc='left', fontsize=9)
            ax.tick_params(labelsize=7.5)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle('Nowcast of the five newest onset weeks at each past hub release (confirmed cases per week, symptom onset)', x=.01, ha='left')
    fig.tight_layout(rect=(0, .05, 1, .98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summarize(d):
    inside = (d.truth >= d.q05) & (d.truth <= d.q95)
    return d.assign(inside=inside, err=d['median'] - d.truth).groupby('model').agg(
        national_wis=('national_wis', 'mean'), province_wis=('province_wis', 'mean'), zone_wis=('zone_wis', 'mean'),
        national_cover90=('inside', 'mean'), national_median_error=('err', 'mean'), n=('truth', 'size')).round(3)


if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/ebola/sitrep-nowcast-backtest')
    out.mkdir(parents=True, exist_ok=True)
    d, f, latest = backtest()
    d.to_csv(out / f'backtest-{latest}.csv', index=False)
    d.attrs['latest'] = latest
    plot(d, out / f'backtest-{latest}.png')
    f.to_csv(out / f'fits-{latest}.csv', index=False)
    old = str((pd.Timestamp(latest) - pd.Timedelta(weeks=2)).date())
    pd.set_option('display.width', 250)
    print(f'\nall origin-weeks, scored on {latest} counts')
    print(summarize(d).to_string())
    print(f'\nweeks ending on or before {old} (nearly complete at {latest})')
    print(summarize(d[d.week <= old]).to_string())
    print('\nnational WIS by lag at the origin')
    print(d.pivot_table(index='lag', columns='model', values='national_wis').round(1).to_string())
    print('\nprovince WIS by lag at the origin')
    print(d.pivot_table(index='lag', columns='model', values='province_wis').round(2).to_string())
    print('\nnational WIS by origin')
    print(d.pivot_table(index='origin', columns='model', values='national_wis').round(1).to_string())
    print(d[d.lag == 0].pivot_table(index=['origin', 'truth'], columns='model', values='median').round(0).to_string())

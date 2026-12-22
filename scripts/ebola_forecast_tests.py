"""Forecast-step tests on the six replayed BDBV rounds (reference dates 31 Oct - 5 Dec), 22 Dec 2026.

Every test keeps the round's sitrep nowcast (the 100 trajectories' five nowcast weeks of the replay file
data/ebola/replay/<release>/sitrep, i.e. the same nowcast the submitted method uses) and replaces only
the 4 forecast weeks. Methods without a network work per trajectory: each province's mean path comes
from that trajectory's own nowcast weeks, the province count is negative binomial around it (size K),
health zones split the province count by their share of the last 3 nowcast weeks (multinomial), the
country is the sum of provinces.
- flat3: mean of the last 3 nowcast weeks, constant.
- trendK_dD: log-linear slope of the last K weeks (log(1+y)), slope damped by D per week
  (mean at horizon h = last fitted level x exp(slope x (D + ... + D^h))), slope clipped to +-0.4/week.
- neural: the replay file itself (12 models, input noise 0.5); also neural x horizon factor learned
  leave-one-round-out from the other rounds' country median ratio (observed / forecast median).
- blends: trajectories 1-50 from one method, 51-100 from the other (same nowcast draws).
Neural training variants (ebola_variants.sbatch) are scored here too when their files are present.

Score: WIS from 23 sample quantiles on the 20 Dec release, natural scale, lower is better, forecast weeks
at least two weeks old in that release, location-weeks every method covers.

    .venv/bin/python scripts/ebola_forecast_tests.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from score_ebola_hub import HUB, score_file, truth_at

REPLAY, VARIANTS, OUT = Path('data/ebola/replay'), Path('data/ebola/variants'), Path('data/ebola/forecast-tests')
RELEASES = ['2026-10-24', '2026-11-01', '2026-11-08', '2026-11-15', '2026-11-22', '2026-11-29']
LEVELS = {0: 'country', 1: 'province', 2: 'health zone'}
rng = np.random.default_rng(1)


def load(f):
    """Hub file -> paths [100, weeks, locations], weeks, locations, header columns."""
    d = pd.read_csv(f, dtype={'forecast_date': str})
    weeks, locs = sorted(d.target_end_date.unique()), list(dict.fromkeys(d.location))
    p = d.pivot_table(index=['output_type_id', 'target_end_date'], columns='location', values='value')[locs]
    return p.to_numpy().reshape(100, len(weeks), len(locs)), weeks, locs, d.iloc[0]


def write(paths, weeks, locs, head, f):
    w, l, k = np.meshgrid(np.arange(len(weeks)), np.arange(len(locs)), np.arange(100), indexing='ij')
    pd.DataFrame(dict(reference_date=head.reference_date, forecast_date=head.forecast_date, target=head.target,
                      target_end_date=np.array(weeks)[w.ravel()], location=np.array(locs)[l.ravel()], output_type='sample',
                      output_type_id=k.ravel() + 1, value=paths[k.ravel(), w.ravel(), l.ravel()])).to_csv(f, index=False)


def history(release, locs, before):
    """Release values for weeks before the nowcast window, [weeks, locations]."""
    t = pd.read_csv(HUB / 'target-data/time-series.csv')
    t = t[(t.as_of == release) & (t.target_end_date < before)].pivot(index='target_end_date', columns='location', values='observation')
    return t.reindex(columns=locs).fillna(0).to_numpy()


def statistical(paths, hist, locs, mean_fn, size):
    """Replace the 4 forecast weeks: provinces NB around mean_fn(series), zones multinomial, country = sum."""
    out = paths.copy()
    prov = [c for c in locs if c.count('-') == 1]
    for i in range(len(paths)):
        series = np.concatenate([hist, paths[i, :5]], 0)
        for p in prov:
            j = locs.index(p)
            m = np.maximum(mean_fn(series[:, j]), 1e-3)
            y = rng.negative_binomial(size, size / (size + m)) if size else rng.poisson(m)
            zones = [locs.index(c) for c in locs if c.startswith(p + '-')]
            share = paths[i, 2:5][:, zones].sum(0) + .1
            share = share / share.sum()
            for h in range(4):
                out[i, 5 + h, zones] = rng.multinomial(y[h], share)
            out[i, 5:, j] = y
        out[i, 5:, locs.index('CD')] = out[i, 5:][:, [locs.index(p) for p in prov]].sum(1)
    return out


def flat3(y):
    return np.full(4, y[-3:].mean())


def trend(k, damp):
    def f(y):
        x = np.log1p(y[-k:])
        slope = np.clip(np.polyfit(np.arange(k), x, 1)[0], -.4, .4)
        level = x.mean() + slope * (k - 1) / 2
        steps = np.cumsum(damp ** np.arange(1, 5))
        return np.expm1(level + slope * steps)
    return f


def trend_skip(k, skip, damp):
    """Slope from the K weeks ending SKIP weeks before the last nowcast week (older, more complete weeks);
    level = mean of the last 3 weeks, then the damped slope."""
    def f(y):
        x = np.log1p(y[-k - skip:len(y) - skip])
        slope = np.clip(np.polyfit(np.arange(k), x, 1)[0], -.4, .4)
        return y[-3:].mean() * np.exp(slope * (1 + np.cumsum(damp ** np.arange(1, 5))))
    return f


def flat_growth(g):
    return lambda y: y[-3:].mean() * g ** np.arange(1, 5)


def calibrated(files_made, rounds):
    """Neural x per-horizon factor from the other rounds: geometric mean of observed / forecast median, country."""
    release, truth, newest = truth_at('2026-12-20')
    ratios = {}
    for r in rounds:
        p, weeks, locs = files_made[r]
        for h in range(4):
            w = weeks[5 + h]
            if ('CD', w) in truth.index and (newest - pd.Timestamp(w)).days // 7 >= 2:
                ratios.setdefault(r, {})[h] = truth[('CD', w)] / np.median(p[:, 5 + h, locs.index('CD')])
    out = {}
    for r in rounds:
        p, weeks, locs = files_made[r]
        q = p.copy()
        for h in range(4):
            rs = [ratios[o][h] for o in ratios if o != r and h in ratios[o]]
            if rs:
                q[:, 5 + h] = np.round(p[:, 5 + h] * np.exp(np.mean(np.log(rs))))
        out[r] = q
    return out


def main():
    OUT.mkdir(exist_ok=True)
    release, truth, newest = truth_at('2026-12-20')
    files = {}
    stat = {'flat3': flat3, 'trend4_d1': trend(4, 1.), 'trend4_d0.8': trend(4, .8), 'trend4_d0.5': trend(4, .5),
            'trend6_d0.8': trend(6, .8), 'trend3_d0.8': trend(3, .8),
            'trendskip2_k4_d0.8': trend_skip(4, 2, .8), 'trendskip2_k4_d1': trend_skip(4, 2, 1.), 'trendskip1_k4_d0.8': trend_skip(4, 1, .8),
            'trendskip2_k6_d0.8': trend_skip(6, 2, .8), 'flat3_x1.05': flat_growth(1.05), 'flat3_x0.95': flat_growth(.95),
            'trendskip2_k6_d1': trend_skip(6, 2, 1.), 'trendskip2_k6_d0.5': trend_skip(6, 2, .5), 'trendskip3_k6_d0.8': trend_skip(6, 3, .8),
            'trendskip2_k8_d0.8': trend_skip(8, 2, .8), 'trendskip1_k6_d0.8': trend_skip(6, 1, .8)}
    neural = {}
    for r in RELEASES:
        f = next((REPLAY / r / 'sitrep/hub/model-output').glob('*/*.csv'))
        paths, weeks, locs, head = load(f)
        hist = history(r, locs, weeks[0])
        files[('neural', r)] = f
        made = {'neural': paths}
        neural[r] = (paths, weeks, locs, head)
        for name, fn in stat.items():
            for size in (30,):
                made[f'{name}_k{size}'] = statistical(paths, hist, locs, fn, size)
        for v in sorted(VARIANTS.glob('*')):
            g = list((v / r / 'sitrep/hub/model-output').glob('*/*.csv'))
            if g:
                made[f'neural_{v.name}'] = load(g[0])[0]
        b = made['flat3_k30'].copy()
        b[50:] = made['trendskip2_k6_d0.8_k30'][50:]
        made['half_flat3_half_trendskip2_k6_d0.8'] = b
        for a in ('flat3_k30', 'trendskip2_k6_d0.8_k30'):
            b = made['neural'].copy()
            b[50:] = made[a][50:]
            made[f'half_neural_half_{a}'] = b
        for name, p in made.items():
            path = OUT / name / f'{head.reference_date}-x.csv'
            path.parent.mkdir(exist_ok=True)
            write(p, weeks, locs, head, path)
            files[(name, r)] = path
        print(r, 'written', len(made), 'methods', flush=True)
    for r, q in calibrated({r: v[:3] for r, v in neural.items()}, RELEASES).items():
        p, weeks, locs, head = neural[r]
        path = OUT / 'neural_calibrated_loro' / f'{head.reference_date}-x.csv'
        path.parent.mkdir(exist_ok=True)
        write(q, weeks, locs, head, path)
        files[('neural_calibrated_loro', r)] = path
    rows = [x for (name, r), f in files.items() for x in score_file(f, truth, newest, model=name)]
    s = pd.DataFrame(rows)
    s = s[(s.role == 'forecast') & (s.lag_in_release >= 2)]
    s['level'] = s.location.str.count('-').map(LEVELS)
    key = ['reference_date', 'location', 'week']
    n = s.groupby(key).model.transform('nunique')
    s = s[n == s.model.nunique()]
    s.to_csv(OUT / 'scores.csv', index=False)
    t = s.pivot_table(index='model', columns='level', values='wis')
    t['NK'] = s[s.location == 'CD-NK'].groupby('model').wis.mean()
    t['IT'] = s[s.location == 'CD-IT'].groupby('model').wis.mean()
    t['country 90% cov'] = s[s.level == 'country'].groupby('model').in90.mean()
    t['zone 90% cov'] = s[s.level == 'health zone'].groupby('model').in90.mean()
    print(t.sort_values('country').round(2).to_string())
    top = t.sort_values('country').index[:8].tolist() + ['neural']
    c = s[(s.level == 'country') & s.model.isin(top)]
    print('\nCountry WIS by weeks after the last data week (1 = first forecast week)')
    print(c.pivot_table(index='model', columns='weeks_after_last_data', values='wis').loc[top].round(1).to_string())
    print('\nCountry WIS by round')
    print(c.pivot_table(index='model', columns='reference_date', values='wis').loc[top].round(1).to_string())
    k = s[(s.location == 'CD-NK') & s.model.isin(top)]
    print('\nNord-Kivu WIS by round')
    print(k.pivot_table(index='model', columns='reference_date', values='wis').loc[top].round(1).to_string())
    t.round(3).to_csv(OUT / 'summary.csv')
    # Other teams on the same reference dates and forecast weeks (country and provinces only: not all cover zones).
    refs = set(s.reference_date)
    other = [x for f in sorted((HUB / 'model-output').glob('*/*.csv')) if f.name[:10] in refs
             for x in score_file(f, truth, newest)]
    o = pd.DataFrame(other)
    o = o[o.forecast_date == o.groupby(['model', 'reference_date']).forecast_date.transform('min')]
    o = o.merge(s[s.model == 'neural'][key], on=key)
    o['level'] = o.location.str.count('-').map(LEVELS)
    ot = o[o.level != 'health zone'].pivot_table(index='model', columns='level', values='wis')
    ot['NK'] = o[o.location == 'CD-NK'].groupby('model').wis.mean()
    ot['n country weeks'] = o[o.level == 'country'].groupby('model').size()
    print('\nHub teams, same forecast location-weeks (first file per round)')
    print(ot.sort_values('country').round(2).to_string())


if __name__ == '__main__':
    main()

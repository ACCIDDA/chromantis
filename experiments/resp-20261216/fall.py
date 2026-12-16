"""Recombine saved forecasts. No model fitting or changes to the submission files."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live-20261216'))
from matched import KEYS, LEVELS, MODELS, ROOT, fitted, live

OUT = Path('output/resp-20261216')
POP = pd.read_csv('production/hubs/FluSight-forecast-hub/auxiliary-data/locations.csv',
                  dtype={'location': str}).set_index('location').population
WEIGHTS = (0, .25, .5, .75, 1)
SCALES = (1., .9, 1.1, .8, 1.2, .7, 1.3)
MED = list(LEVELS).index(.5)


def loss(q, y):
    diff = y[:, None] - q
    return (2 * (LEVELS - (diff < 0)) * diff).mean(1)


def scale(q, factor, count):
    mid = q[..., MED:MED+1]
    v = mid + (q - mid) * factor
    return np.floor(v.clip(min=0) + .5) if count else v.clip(0, 1)


def scores(q, y, count):
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= -1e-9).all()
    lo, a, m, b, hi = q[:, [2, 6, MED, -7, -3]].T
    units = 1 if count else 100
    return pd.DataFrame(dict(
        wis=units * loss(q, y), logwis=loss(np.log1p(q), np.log1p(y)) if count else np.nan,
        bias=units * (m-y), mae=units * abs(m-y), c50=(a <= y) & (y <= b),
        c90=(lo <= y) & (y <= hi), width50=units * (b-a), width90=units * (hi-lo),
        below=y < lo, above=y > hi))


def windows(hub):
    for past in (True, False):
        q, obs = fitted(hub, ROOT/'heldout') if past else live(hub)
        idx = q[hub if past else 'submitted'].index
        if past and hub == 'covid':
            dates = sorted(idx.unique('reference_date'))
            idx = idx[idx.get_level_values('reference_date').isin(dates[3:9]+dates[12:])]
        z = idx.to_frame(index=False).merge(obs, on=KEYS[1:], validate='m:1').dropna()
        z['fall'] = z.reference_date.str[:4].astype(int)
        z['h'] = (pd.to_datetime(z.target_end_date)-pd.to_datetime(z.reference_date)).dt.days // 7
        z['size_group'] = np.select([z.location == 'US', z.location.map(POP) >= 10_000_000],
                              ['US', '10M+'], default='<10M')
        assert z.location.isin(POP.index).all() and z.h.between(0,3).all()
        for (year, target), f in z.groupby(['fall','target']):
            ix = pd.MultiIndex.from_frame(f[KEYS])
            assert ix.is_unique
            pred = {k: v.loc[ix, LEVELS].to_numpy(dtype=float) for k, v in q.items()}
            yield year, target, f.reset_index(drop=True), pred


def analyze(hub, target, data):
    parent = 'b7' if hub == 'flusight' else hub
    new = MODELS[hub][1]
    count = target.endswith('hosp')
    rows, calibration, influence = [], [], []
    base, far, costs = {}, {}, {}
    for year, (f, pred) in data.items():
        a, b = pred[parent], pred[new]
        base[year] = scale((a+b)/2, 1., count)
        far[year] = f.h.to_numpy() >= 2
        y = f.observation.to_numpy()
        # Use state/DC residuals only. Precompute WIS sums by horizon on held-out folds.
        if year < 2026:
            for h in range(4):
                i = ((f.h == h) & (f.size_group != 'US')).to_numpy()
                costs[year,h] = np.array([loss(scale(base[year][i], s, count), y[i]).sum() for s in SCALES])
    for year, (f, pred) in data.items():
        y = f.observation.to_numpy()
        a, b = pred[parent], pred[new]
        common = dict(hub=hub, target=target, fall=year)
        models = dict(pred)
        for near in WEIGHTS:
            for later in WEIGHTS:
                w = np.where(far[year], later, near)[:, None]
                models[f'w{near:g}-{later:g}'] = scale(a*(1-w)+b*w, 1., count)
        # Both two-fold swaps are retrospective. The 2024 fold's predictors trained on 2025.
        for years in ([(2024, 2025), (2025,)] if year == 2026 else [(2025 if year == 2024 else 2024,)]):
            label = 'width-from-' + '-'.join(map(str, years))
            adj = base[year].copy()
            for h in range(4):
                s = SCALES[np.argmin(sum(costs[fold,h] for fold in years))]
                calibration.append(dict(**common, model=label, h=h, scale=s))
                i = f.h.to_numpy() == h
                adj[i] = scale(adj[i], s, count)
            np.testing.assert_array_equal(adj[:,MED], base[year][:,MED])
            models[label] = adj
        # Counterfactual swap, with zero clipping and integer rounding for admissions.
        models['parent-spread-new-median'] = scale(a-a[:,[MED]]+b[:,[MED]], 1., count)
        models['new-spread-parent-median'] = scale(b-b[:,[MED]]+a[:,[MED]], 1., count)
        states = (f.size_group != 'US').to_numpy()
        half = loss(base[year], y)
        opposite = (a[:,MED]-y)*(b[:,MED]-y) < 0
        groups = {'states': states, 'US': ~states}
        for k in ['10M+', '<10M']:
            groups[k] = (f.size_group == k).to_numpy()
        for h in range(4):
            groups[f'h{h}'] = states & (f.h.to_numpy() == h)
        groups['h2-3'] = states & far[year]
        groups['latest-three'] = states & f.reference_date.isin(sorted(f.reference_date.unique())[-3:]).to_numpy()
        if hub == 'rsv' and year == 2024:
            early = (f.reference_date < '2024-11-09').to_numpy()
            groups.update({'before-first-mandatory-week-visible':states & early, 'later':states & ~early})
        for name, q in models.items():
            result = scores(q, y, count)
            for group, mask in groups.items():
                if not mask.any():
                    continue
                rows.append(dict(**common, model=name, group=group, n=mask.sum(),
                                 opposite=opposite[mask].mean(), **result[mask].mean().to_dict()))
            by = pd.DataFrame(dict(ref=f.reference_date, score=result.wis, half=half*(1 if count else 100),
                                   n=1))[states].groupby('ref').sum()
            left = by.sum()-by
            for issue, r in by.iterrows():
                influence.append(dict(**common, model=name, issue=issue, n=int(r.n), wis=r.score/r.n,
                                      delta_vs_half=(r.score-r.half)/r.n,
                                      omitted_change_pct=100*(left.loc[issue,'score']/left.loc[issue,'half']-1)))
    return rows, calibration, influence


def plot(hub, data):
    """Same issue and the three most populous states across diseases, chosen without errors."""
    import matplotlib.pyplot as plt
    year = 2026
    f, pred = data[year]
    parent = 'b7' if hub == 'flusight' else hub
    challenger = MODELS[hub][1]
    label = {'flusight': ('Flu', 'B7', 'Exact holidays'), 'covid': ('COVID-19', 'Six models', 'National GRU'),
             'rsv': ('RSV', 'Four models', 'Neighbor GRU')}[hub]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    names = pd.read_csv('production/hubs/FluSight-forecast-hub/auxiliary-data/locations.csv',
                        dtype={'location': str}).set_index('location').location_name
    blended = scale((pred[parent]+pred[challenger])/2, 1., True)
    for ax, loc in zip(axes, POP.drop('US').nlargest(3).index):
        i = f.index[(f.location == loc) & (f.reference_date == '2026-11-21')]
        assert list(f.loc[i, 'h']) == list(range(4))
        x = np.arange(4)
        ax.fill_between(x, blended[i,2], blended[i,-3], color='#dce5f0', label='50/50 central 90%')
        for q, name, color in [(pred[parent], label[1], '#326aa1'), (pred[challenger], label[2], '#c35420'),
                              (blended, '50/50', '#357b63')]:
            ax.plot(x, q[i,MED], color=color, lw=2, label=name)
        ax.plot(x, f.loc[i,'observation'], 'o--', color='#202633', label='Reported by Dec 16')
        ax.set(title=names[loc], xticks=x, xticklabels=['Nov 21', 'Nov 28', 'Dec 5', 'Dec 12'], ylim=(0,None))
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Weekly hospital admissions')
    fig.suptitle(f'{label[0]}  |  Forecast medians from archived November 18, 2026 inputs', fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5,.078),
               frameon=False, ncol=5)
    fig.text(.5,.03,'Fixed fits on 2022–23 through 2025–26 with simulated preliminary reports and revised admissions and ED labels. '
             '50/50 averages matching quantiles.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.16,1,.95))
    fig.savefig(OUT/f'{hub}-nov18.png', dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = [[], [], []]
    for hub in MODELS:
        sets = {}
        for year, target, f, pred in windows(hub):
            sets.setdefault(target, {})[year] = (f, pred)
        for target, data in sets.items():
            if target.endswith('hosp'):
                plot(hub, data)
            for dest, rows in zip(out, analyze(hub, target, data)):
                dest.extend(rows)
    summary = pd.DataFrame(out[0])
    old = pd.read_csv(OUT/'admissions-by-horizon.csv')
    old = old[(old.h == 'all') & (old.model == 'new-0.5-0.5')].sort_values(['hub','fall'])
    half = summary[(summary.group == 'states') & summary.target.str.endswith('hosp') &
                   (summary.model == 'w0.5-0.5')].sort_values(['hub','fall'])
    np.testing.assert_allclose(half[['n','wis','logwis']], old[['n','wis','logwis']], rtol=1e-7)
    for key, rows in zip(('scores','widths','issues'), out):
        pd.DataFrame(rows).to_csv(OUT/f'fall-{key}.csv', index=False)
    print(half[['hub','fall','n','wis','logwis','c50','c90']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()

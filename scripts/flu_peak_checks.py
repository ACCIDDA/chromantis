"""Two checks on saved flu forecasts around the peak (2026-12-08).

Check 2 -- does a change (first: pre-2022 ILI pretraining) make the model less overconfident at the season high?
  Paired child-minus-parent differences with 2 SE over seeds and over states (scripts/flu_peak_checks.py paired()).
  Bq.smp.ll1 (no pretraining) against Bq.smp.ll1.ili (same recipe + ili_training=pretrain), seeds 44-51 each.
  Main: flu-s-r06 / flu-s-r11 (2024-25 and 2025-26 held out in turn, archived Wednesday reports as inputs).
  Guard: flu-s-g06 / flu-s-g11 (2023-24 held out, artificial reports). Each seed scored on its own, then averaged.
  Situation: the state's finalized admissions at the forecast's newest week are at their season high so far (within
  0.05 log) and rose >= 0.1 log over 2 weeks (finalized values stand in for the reports; same rule as
  scripts/flu_turn_signals.py). Reported: bias = log(1 + median) - log(1 + truth) (negative = too low), share of truths
  above the 75% / 95% quantiles and below the 25% / 5% (calibrated: 0.25 / 0.05 each), WIS of log(1 + admissions)
  (lower is better).
Check 5 -- where in the calendar do the errors of masked candidate A fall?
  24-seed mixture of Bq.smp.ll1.nm10 + ref.B.nm10 + Ar.peak.nokinsa.nm10 (flu-st-mix-m24 main, flu-st-mix-g24 guard),
  by the target week counted from Christmas (week 0 = the target week containing 25 December).

    .venv/bin/python scripts/flu_peak_checks.py   (in the Longleaf campaign folder)
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

L = np.array([.01, .025, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99])
E = Path('data/experiments')


def runs(exp, name):
    """{seed: run folder} of the complete seeds 44-51 of `name` in experiment `exp`."""
    return {int(r['seed']): E / exp / r['attempt'] for r in csv.DictReader(open(E / exp / 'runs.csv'))
            if r['name'] == name and r['status'] == 'complete' and 44 <= int(r['seed']) <= 51}


def tasks(folder):
    out = []
    for sd in sorted(Path(folder).glob('eval_*')):
        f = np.load(sd / 'corrected' / 'forecasts.npz' if (sd / 'corrected').exists() else sd / 'forecasts.npz')
        q, y, m = f['quantiles'][..., 0, :], f['truth'][..., 0, :], f['mask'][..., 0, :]
        td, ce, locs = f['target_dates'].astype('datetime64[D]'), f['context_end'].astype('datetime64[D]'), [str(l) for l in f['locations']]
        weeks = np.unique(td)
        curve = np.full((len(weeks), len(locs)), np.nan)  # finalized log(1 + admissions) by target week
        for h in range(y.shape[1]):
            k = np.searchsorted(weeks, td[:, h])
            curve[k] = np.where(m[:, h], np.log1p(np.maximum(y[:, h], 0)), curve[k])
        lq, lt = np.log1p(np.maximum(q, 0)), np.log1p(np.maximum(y, 0))
        pin = np.where(lt[None] >= lq, L[:, None, None, None] * (lt[None] - lq), (1 - L[:, None, None, None]) * (lq - lt[None]))
        wis = 2 * pin.mean(0)
        season_start = weeks[0]
        peak_week = weeks[np.nanargmax(np.where(np.isfinite(curve), curve, -np.inf), 0)]
        for i in range(y.shape[0]):
            month = int(str(ce[i])[5:7])
            if 6 <= month <= 9:
                continue
            k0 = np.searchsorted(weeks, ce[i])
            if k0 >= len(weeks) or weeks[k0] != ce[i] or k0 < 2:
                continue
            now, before = curve[k0], curve[k0 - 2]
            run = np.nanmax(curve[:k0 + 1], 0)
            high_rising = (now >= run - .05) & (now - before >= .1)
            for h in range(y.shape[1]):
                t = td[i, h]
                xmas = np.datetime64(f'{t.astype(object).year if t.astype(object).month >= 7 else t.astype(object).year - 1}-12-25')
                wk_xmas = int((t - xmas).astype(int) // 7)  # 0 = the week (ending Saturday) holding 25 Dec
                for l, loc in enumerate(locs):
                    if loc == 'US' or not m[i, h, l]:
                        continue
                    out.append((sd.name[5:], loc, h, bool(high_rising[l]), wk_xmas,
                                abs(int((t - peak_week[l]).astype(int) // 7)) <= 2, int((peak_week[l] - xmas).astype(int) // 7),
                                wis[i, h, l], lq[11, i, h, l] - lt[i, h, l], lt[i, h, l] > lq[16, i, h, l],
                                lt[i, h, l] > lq[20, i, h, l], lt[i, h, l] < lq[6, i, h, l], lt[i, h, l] < lq[2, i, h, l],
                                lq[20, i, h, l] - lq[2, i, h, l]))
    return pd.DataFrame(out, columns=['season', 'location', 'h', 'high_rising', 'wk_xmas', 'peak_window', 'peak_vs_xmas',
                                      'wis', 'bias', 'above75', 'above95', 'below25', 'below05', 'width90'])


METRICS = ['bias', 'above95', 'below05', 'outside90', 'width90', 'wis']
CHECK2 = [('main: 2024-25 and 2025-26 held out, archived reports', [
              ('Bq.smp.ll1: + ILI pretraining (flu search rounds 6 / 11)', ('flu-s-r06', 'Bq.smp.ll1'), ('flu-s-r11', 'Bq.smp.ll1.ili'))]),
          ('guard: 2023-24 held out, artificial reports', [
              ('Bq.smp.ll1: + ILI pretraining (flu search rounds 6 / 11)', ('flu-s-g06', 'Bq.smp.ll1'), ('flu-s-g11', 'Bq.smp.ll1.ili'))])]


def by_location(exp, name, situation):
    """{seed: per (season, location) means over tasks and horizons} in one situation."""
    out = {}
    for seed, r in runs(exp, name).items():
        d = tasks(r)
        d['outside90'] = d.above95 | d.below05
        d = {'at season high and rising': d[d.high_rising], 'peak window': d[d.peak_window], 'all tasks': d}[situation]
        out[seed] = d.groupby(['season', 'location'])[METRICS].mean()
    return out


def paired(label, pairs, draws=2000):
    """Child minus parent on the same seeds, by situation. Uncertainty two ways: 2 x SE over seeds (paired seed
    differences) and 2 x SE from resampling the 51 states with replacement (same states in every season; seed means)."""
    rng = np.random.default_rng(0)
    print(f'\n-- {label}')
    for title, parent, child in pairs:
        print(f'\n{title}: child minus parent; calibrated: above95 = below05 = 0.05, outside90 = 0.10')
        for situation in ('at season high and rising', 'peak window', 'all tasks'):
            a, b = by_location(*parent, situation), by_location(*child, situation)
            seeds = sorted(set(a) & set(b))
            if not seeds:
                print(f'  {situation}: no paired seeds yet')
                continue
            pa = sum(a[s] for s in seeds) / len(seeds)
            pb = sum(b[s] for s in seeds) / len(seeds)
            total = lambda t: t.groupby('season').mean().mean()
            per_seed = pd.DataFrame([total(b[s]) - total(a[s]) for s in seeds])
            diff = pb - pa
            locs = diff.index.get_level_values('location').unique()
            boot = []
            for _ in range(draws):
                pick = rng.choice(locs, len(locs))
                boot.append(pd.concat([diff.xs(l, level='location') for l in pick]).groupby('season').mean().mean())
            boot = pd.DataFrame(boot)
            t = pd.DataFrame({'parent': total(pa), 'child': total(pb), 'diff': total(pb) - total(pa),
                              '2SE seeds': 2 * per_seed.std() / np.sqrt(len(seeds)), '2SE states': 2 * boot.std()})
            seasons = (pb - pa).groupby('season').mean().T.add_prefix('diff ')
            print(f'  {situation} ({len(seeds)} seeds):')
            print(pd.concat([t, seasons], axis=1).round(3).to_string())


def summary(d, by):
    return d.groupby(by, observed=True).agg(n=('wis', 'size'), bias=('bias', 'mean'), above75=('above75', 'mean'),
                                            above95=('above95', 'mean'), below25=('below25', 'mean'),
                                            below05=('below05', 'mean'), wis=('wis', 'mean'))


def main():
    pd.set_option('display.width', 250, 'display.max_rows', 300)
    for label, pairs in CHECK2:
        paired(label, pairs)

    print('\n== Check 5: masked candidate A (24-seed mixture) by target week from Christmas')
    for label, exp in (('main 2024-25 + 2025-26', 'flu-st-mix-m24'), ('guard 2023-24', 'flu-st-mix-g24')):
        d = tasks(E / exp / 'A [24 seeds]-mixture')
        d['week from Christmas'] = pd.cut(d.wk_xmas, [-99, -7, -5, -3, -1, 0, 2, 4, 6, 9, 99],
                                          labels=['<= -7', '-6..-5', '-4..-3', '-2..-1', '0', '+1..+2', '+3..+4', '+5..+6', '+7..+9', '>= +10'])
        print(f'\n-- {label}: state peak weeks relative to Christmas (count of states):')
        pk = d.drop_duplicates(['season', 'location']).groupby('season').peak_vs_xmas.describe(percentiles=[.25, .5, .75])
        print(pk[['count', '25%', '50%', '75%', 'min', 'max']].to_string())
        print('All tasks, by target week from Christmas, seasons pooled:')
        s = summary(d, ['week from Christmas'])
        s['share_in_peak_window'] = d.groupby('week from Christmas', observed=True).peak_window.mean()
        print(s.round(3).to_string())
        print('By held-out season: mean bias (negative = too low) / WIS')
        print(summary(d, ['week from Christmas', 'season'])[['bias', 'wis']].unstack('season').round(3).to_string())
        print('Peak-window tasks only, by week from Christmas and season: bias / WIS / n')
        print(summary(d[d.peak_window], ['week from Christmas', 'season'])[['bias', 'wis', 'n']].unstack('season').round(3).to_string())


if __name__ == '__main__':
    main()

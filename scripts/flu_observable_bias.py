"""Bias and calibration of masked candidate A by what is observable at the forecast date (2026-12-07).

Groups every state forecast by the 2-week log growth and whether the state sits at its running season maximum, both
from finalized values (an approximation of what the Wednesday reports showed), instead of by the outcome (peak window).
Run in the Longleaf campaign folder: .venv/bin/python scripts/flu_observable_bias.py
"""
import numpy as np, pandas as pd
from pathlib import Path
L = np.array([.01, .025, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99])
rows = []
for exp in ('flu-st-mix-m24', 'flu-st-mix-g24'):
    for sd in sorted(Path(f'data/experiments/{exp}/A [24 seeds]-mixture').glob('eval_*')):
        f = np.load(sd / 'corrected' / 'forecasts.npz')
        q, y, m = f['quantiles'][..., 0, :], f['truth'][..., 0, :], f['mask'][..., 0, :]
        td, ce, locs = f['target_dates'], f['context_end'], [str(l) for l in f['locations']]
        look = {}
        for i in range(y.shape[0]):
            for h in range(4):
                for l in range(len(locs)):
                    if m[i, h, l]:
                        look[(str(td[i, h]), l)] = np.log1p(max(y[i, h, l], 0))
        for i in range(y.shape[0]):
            month = int(str(ce[i])[5:7])
            if 6 <= month <= 9:
                continue
            t = np.datetime64(str(ce[i]))
            for l, loc in enumerate(locs):
                if loc == 'US':
                    continue
                past = [look.get((str(t - np.timedelta64(7 * k, 'D')), l)) for k in range(0, 3)]
                if any(p is None for p in past):
                    continue
                season = [v for (d, ll), v in look.items() if ll == l and d <= str(t) and d >= str(t - np.timedelta64(7 * 30, 'D'))]
                run_max = max(season)
                curve = {d: v for (d, ll), v in look.items() if ll == l}
                peak = max(curve, key=curve.get)
                for h in range(4):
                    if not m[i, h, l]:
                        continue
                    lt, lq = np.log1p(max(y[i, h, l], 0)), np.log1p(np.maximum(q[:, i, h, l], 0))
                    pin = np.where(lt >= lq, L * (lt - lq), (1 - L) * (lq - lt))
                    gap = (np.datetime64(str(td[i, h])) - np.datetime64(peak)).astype(int) // 7
                    rows.append(dict(season=sd.name[5:], h=h, g2=past[0] - past[2], below_max=run_max - past[0], level=past[0],
                                     wis=2 * pin.mean(), bias=lq[11] - lt, up50=lt > lq[16], up90=lt > lq[19],
                                     peakwin=abs(gap) <= 2))
d = pd.DataFrame(rows)
d['growth (2 wk, log)'] = pd.cut(d.g2, [-9, -.2, .1, .4, .8, 9], labels=['falling', 'flat', '+0.1..0.4', '+0.4..0.8', '>+0.8'])
d['at season high'] = np.where(d.below_max < .05, 'at running max', 'below it')
pd.set_option('display.width', 200)
for name, sub in (('main 2024-25 + 2025-26', d[d.season != '2023-2024']), ('guard 2023-24', d[d.season == '2023-2024'])):
    print(f'\n== {name}: median bias log(median/truth) (0 = unbiased), share of truths above the 75% / 95% quantile (calibrated: 0.25 / 0.05)')
    g = sub.groupby(['growth (2 wk, log)', 'at season high', 'h'], observed=True)
    t = g.agg(n=('bias', 'size'), bias=('bias', 'mean'), above75=('up50', 'mean'), above95=('up90', 'mean'), wis=('wis', 'mean'))
    print(t.round(3).unstack('h').to_string())
    print('share of these tasks in the peak window:')
    print(sub.groupby(['growth (2 wk, log)', 'at season high'], observed=True).peakwin.mean().round(2).unstack().to_string())

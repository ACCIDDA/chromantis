"""Pipe calibration.py rp11-trace --mixture into this script."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(data):
    out = Path('output/resp-20261211')
    out.mkdir(parents=True, exist_ok=True)
    assert set(data.mixture_seeds) == {8} and set(data.evaluation_inputs) == {'archived_with_fills'}
    table = data.set_index(['season', 'group', 'name']).sort_index()
    assert table.index.is_unique
    models = ['Ar.12', 'ArCurve.12', 'Bq.12', 'Bq.24', 'B.12', 'B.24']
    labels = ['Small, weekly levels · 12 weeks', 'Small, gradual turn · 12 weeks',
              'Wide, weekly levels · 12 weeks', 'Wide, weekly levels · 24 weeks',
              'Wide, direct quantiles · 12 weeks', 'Wide, direct quantiles · 24 weeks']
    navy, grey = '#15364c', '#435c70'
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.3), sharey=True)
    fig.subplots_adjust(left=.225, right=.97, top=.726, bottom=.308, wspace=.17)
    fig.text(.04, .923, 'Flu admissions   /   Tracking the national season week by week', weight='bold', color=navy, size=19)
    fig.text(.04, .867, 'Change in weighted interval score for log(1 + admissions) against the same model trained without the extra national summary. Lower is better.',
             size=11, color=grey)
    y = np.arange(6)[::-1]
    for ax, group, title in zip(axes, ['all', 'retrospective_peak', 'rising'],
                                ['October–May', 'Near the seasonal peak', 'Rising admission reports']):
        ax.axvline(0, color=grey, lw=1)
        ax.axhspan(4.5, 5.5, color='#e8f3f4', zorder=-2)
        for season, offset, color in [('2024-2025', .19, '#196e9f'), ('2025-2026', -.19, '#b14e22')]:
            w = table.loc[(season, group), 'wis']
            for mode, dy, marker, description in [('ordered', .082, 'o', 'weekly sequence'), ('average', -.082, 's', 'time average')]:
                delta = [100 * (w[n + '.' + mode] / w[n] - 1) for n in models]
                ax.scatter(delta, y + offset + dy, marker=marker, edgecolor=color, facecolor=color if mode == 'ordered' else 'white',
                           s=40, lw=1.4, zorder=3, label=f'{season[:4]}–{season[-2:]}  {description}')
        ax.set_title(title, loc='center', size=12, pad=12, weight='bold', color=navy)
        ax.set_yticks(y, labels)
        ax.set_ylim(-.5, 5.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=grey, labelsize=10)
        ax.grid(axis='x', color='#d6e0e6', lw=.7)
        ax.xaxis.set_major_formatter('{x:g}%')
    limit = np.ceil(max(abs(x) for ax in axes for x in ax.get_xlim()) / 5) * 5
    for ax in axes:
        ax.set_xlim(-limit, limit)
        ax.set_xticks(np.linspace(-limit, limit, 5))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(.032, .807), frameon=False, ncols=4, fontsize=10)
    notes = [
        'Every forecast mixes eight fits. Each test held out one season and trained on the other three from 2022–23 through 2025–26. The 2024–25 test includes a later training season.',
        'All models used simulated preliminary reports, up to 35 days of date shifts, 10% masking of the latest week, and finalized flu admissions and emergency visit shares as labels.',
        'Local histories retained their weekly order. An extra recurrent network summarized state reports in four numbers, using weekly cross-state statistics or their averages over time.',
        'Small networks used corrected histories and peak loss. Wide networks used neighbors and reconstructed recent weeks. History lengths are shown beside each model.',
        'Evaluation used tree-adjusted Wednesday archives with gaps filled, states and DC, horizons 0–3. Peak weeks are within 14 days of the observed state maximum.',
        'Rising requires four available admission reports and at least 20% growth across consecutive fortnight totals after adding one to each. Grouping excludes archive fills.',
    ]
    for i, note in enumerate(notes):
        fig.text(.04, .214 - .034 * i, note, size=9.7, color=grey)
    data.to_csv(out / 'flu-trace.csv', index=False)
    fig.savefig(out / 'flu-trace.png', dpi=155, bbox_inches='tight', pad_inches=.25)


if __name__ == '__main__':
    draw(pd.read_csv(sys.stdin))

"""Pipe calibration.py rp11-turn-repeat --mixture into this script."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(data):
    dst = Path('output/resp-20261211')
    dst.mkdir(parents=True, exist_ok=True)
    data = data[data.group.isin(['all', 'retrospective_peak', 'rising'])].copy()
    assert set(data.mixture_seeds) == {16} and set(data.evaluation_inputs) == {'archived_with_fills'}
    table = data.set_index(['season', 'group', 'name']).sort_index()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 8.4), sharey=True)
    fig.subplots_adjust(top=.737, bottom=.30, left=.236, right=.967, wspace=.19)
    navy, grey = '#15364c', '#435c70'
    fig.text(.04, .925, 'Flu admissions   /   Does modeling a turn in growth help?', size=20, weight='bold', color=navy)
    fig.text(.04, .871, 'Change in weighted interval score for log(1 + admissions) relative to predicting weekly levels with the same network and calendar.',
             size=11, color=grey)
    fig.text(.04, .833, 'Lower is better. Each point compares two mixtures of 16 independently retrained models using the same seeds.', size=11, color=grey)
    rows = [('shift', 'gradual', 'Shifted dates, gradual turn'), ('shift', 'free', 'Shifted dates, free growth'),
            ('exact', 'gradual', 'Exact dates + holidays, gradual turn'), ('none', 'gradual', 'No calendar, gradual turn')]
    y = np.array([8, 7, 6, 5, 3, 2, 1, 0])
    for ax, group, title in zip(axes, ['all', 'retrospective_peak', 'rising'],
                                ['October–May', 'Near the seasonal peak', 'Rising reports']):
        ax.axvline(0, color=grey, lw=1)
        ax.axhspan(4.5, 8.5, color='#eff5f8', zorder=-2)
        for season, offset, color in [('2024-2025', .15, '#196e9f'), ('2025-2026', -.15, '#b14e22')]:
            w = table.loc[(season, group), 'wis']
            change = [100 * (w[f'{f}.{c}.{d}'] / w[f'{f}.{c}.standard'] - 1)
                      for f in ['Ar', 'Bq'] for c, d, _ in rows]
            ax.scatter(change, y + offset, c=color, s=43, label=season[:4] + '–' + season[-2:], zorder=3)
        ax.set_title(title, weight='bold', color=navy, size=13, pad=11)
        ax.set_ylim(-.55, 8.6)
        ax.set_yticks(y, [label for _, _, label in rows] * 2)
        ax.tick_params(colors=grey, length=0, pad=7, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter('{x:g}%')
        ax.grid(axis='x', color='#d6e0e6', lw=.7)
    bound = max(5, np.ceil(max(abs(x) for ax in axes for x in ax.get_xlim()) / 5) * 5)
    for ax in axes:
        ax.set_xlim(-bound, bound)
        ax.set_xticks(np.linspace(-bound, bound, 5))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(.033, .787),
               frameon=False, ncols=2, fontsize=11)
    fig.text(.04, .747, 'Small network', color=navy, weight='bold', size=11)
    fig.text(.04, .501, 'Wide network', color=navy, weight='bold', size=11)
    notes = [
        'Each model held out 2024–25 or 2025–26 and trained on the other three seasons of 2022–23 through 2025–26. The 2024–25 test includes a later training season.',
        'Training used simulated preliminary histories and finalized flu admissions and emergency visit shares. Shifted dates use up to 35 days of jitter without holidays.',
        'The small network used corrected histories and a peak loss. The wide one reconstructed recent weeks and used neighbors. Both masked the latest week 10% of the time.',
        'The gradual decoder blends two learned growth rates over a week. Free growth allows changes each week. Neither adds a training loss for continued growth.',
        'Evaluation used tree-adjusted Wednesday archives with gaps filled from later data, states and DC, weeks 0–3. Peak dates are within 14 days of each state’s maximum.',
        'Rising requires four observed admission reports and a gain of at least 20% between consecutive two-week totals after adding one to each.',
    ]
    for i, note in enumerate(notes):
        fig.text(.04, .208 - .033 * i, note, size=9.7, color=grey)
    data.to_csv(dst / 'flu-turn.csv', index=False)
    fig.savefig(dst / 'flu-turn.png', dpi=155, bbox_inches='tight', pad_inches=.25)


if __name__ == '__main__':
    draw(pd.read_csv(sys.stdin))

"""Recreate the flu path comparison from both learning rate studies on Longleaf."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path('output/resp-20261211')
MEASURES = ['Weekly admissions', 'Near seasonal peak', 'Week of maximum', 'Size of maximum',
            'Four-week total', 'Change in maxima', 'Continued growth', 'Size of weekly change']


def collect():
    from path_summary import main
    rows = []
    for rate, experiment in [('half', 'rp11-dynamics-slow'), ('higher', 'rp11-dynamics-fast')]:
        results = main(experiment)
        for family, label in [('Ar', 'Small'), ('Bq', 'Wide')]:
            a, b = results[family + '.standard'], results[family + '.smooth']
            delta = (b - a).mean(1)
            for i, name in enumerate(MEASURES):
                rows.append([label, rate, name, a[:, 0, i].mean(), b[:, 0, i].mean(),
                             a[:, 1, i].mean(), b[:, 1, i].mean(), delta[:, i].mean(),
                             2 * delta[:, i].std(ddof=1) / np.sqrt(len(delta))])
    return pd.DataFrame(rows, columns=['family', 'rate', 'measure', 'standard_2024_25', 'gradual_2024_25',
                                      'standard_2025_26', 'gradual_2025_26', 'paired_difference', 'two_se'])


def plot(table):
    navy, grey = '#142f46', '#486075'
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 8.5), sharey=True)
    fig.subplots_adjust(left=.21, right=.97, top=.745, bottom=.305, wspace=.10)
    fig.text(.043, .932, 'Forecasting the highest week in a four-week flu trajectory', weight='bold', size=20, color=navy)
    fig.text(.043, .881, 'Score change after fitting a gradual change in growth with extra training on whether and by how much the second fortnight exceeds the first.',
             size=11, color=grey)
    fig.text(.043, .842, 'Negative values favor the growth model over the weekly level model. Bars show twice the paired standard error across eight training seeds.',
             size=11, color=grey)
    y = np.arange(6)[::-1]
    for ax, family in zip(axes, ['Small', 'Wide']):
        ax.set_title(family + ' network', color=navy, weight='bold', loc='left', pad=12)
        ax.axvline(0, color=navy, lw=1)
        ax.axhspan(3.5, 5.5, color='#f1f5f8', zorder=-2)
        for rate, offset, color in [('half', .14, '#176ca2'), ('higher', -.14, '#a54617')]:
            data = table[(table.family == family) & (table.rate == rate)].set_index('measure')
            data = data.loc[[MEASURES[i] for i in [0, 1, 2, 3, 4, 6]]]
            scale = 200 / (data.standard_2024_25 + data.standard_2025_26)
            ax.errorbar(data.paired_difference * scale, y + offset, xerr=data.two_se * scale,
                        fmt='o', ms=6, capsize=3, lw=1.6, color=color,
                        label='Half rate' if rate == 'half' else '1.5× rate')
        ax.set_xlim(-26, 26)
        ax.set_ylim(-.5, 5.5)
        ax.set_xticks([-20, -10, 0, 10, 20], ['−20%', '−10%', '0', '+10%', '+20%'])
        ax.set_yticks(y, ['Weekly admissions', 'Near seasonal peak', 'Week of maximum',
                         'Size of maximum', 'Four-week total', 'Higher in weeks 3–4'])
        ax.tick_params(length=0, pad=8, colors=grey, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.legend(loc='lower right', bbox_to_anchor=(1, 1.012), ncols=2, frameon=False, fontsize=10)
    notes = [
        'Shaded rows score state and DC admissions for horizons 0–3 in October–May, including a subset within 14 days of each state’s seasonal peak.',
        'The other rows score complete four-week windows. Scores use WIS for timing and log counts, and Brier score for a higher second-fortnight maximum.',
        'Each model held out 2024–25 or 2025–26 and trained on the other three seasons of 2022–26. Both seasons carry equal weight. Seed variation excludes season uncertainty.',
        'Inputs simulated preliminary reports with date shifts up to 35 days. Labels were finalized flu admissions and ED shares. Evaluation used tree-adjusted archives with gaps filled.',
        'The small model used corrected training histories and peak loss. The wide model used neighbors and reconstructed recent weeks. Base learning rates were 0.002 and 0.0005.',
    ]
    for i, note in enumerate(notes):
        fig.text(.043, .213 - i * .034, note, size=9.5, color=grey)
    fig.savefig(ROOT / 'flu-paths.png', dpi=155, bbox_inches='tight', pad_inches=.25)


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    data = collect()
    data.to_csv(ROOT / 'flu-paths.csv', index=False)
    plot(data)

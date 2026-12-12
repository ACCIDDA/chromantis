"""Plot the flu archive replay. Regenerate the input on Longleaf from the repository root.

mkdir -p output/resp-20261211
for flag in --archived ""; do
    .venv/bin/python experiments/resp-20261211/calibration.py rp11-turn \
        Ar.standard Ar.growth Ar.gradual Bq.standard Bq.growth Bq.gradual --mixture $flag
done | awk 'NR==1 || /,complete,|,rising,|,missing,/' >output/resp-20261211/flu-archive.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root = Path('output/resp-20261211')
    table = pd.read_csv(root / 'flu-archive.csv')
    rows = table.query("evaluation_inputs == 'archived_no_fills' and signal == 'nhsn_flu_admissions'")
    scores = rows.pivot(index=['season', 'group'], columns='name', values='wis')
    navy, blue, teal, grey = '#152f49', '#3463ae', '#087c70', '#4b6375'
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 8.6))
    fig.subplots_adjust(left=.203, right=.97, wspace=.13, top=.765, bottom=.26)
    fig.text(.04, .932, 'Flu forecasts benefit most from growth modeling when reports are missing',
             size=19, weight='bold', color=navy)
    fig.text(.04, .887, 'Change in log admission WIS versus predicting weekly levels with the same network. '
             'Negative values favor growth modeling.', size=12, color=grey)
    y = np.array([7, 6, 4.5, 3.5, 2, 1])
    for ax, season in zip(axes, ['2024-2025', '2025-2026']):
        ax.set_title(season[:4] + '–' + season[-2:], weight='bold', loc='left', color=navy, pad=10)
        ax.set_xlim(-48, 35)
        ax.set_ylim(.4, 7.64)
        ax.axvline(0, lw=1, color='#97a9b9')
        for split in [5.25, 2.75]:
            ax.axhline(split, lw=.8, color='#dce5ec')
        for head, offset, color, label in [('growth', .20, blue, 'Free changes in growth'),
                                           ('gradual', -.20, teal, 'Gradual change between two slopes')]:
            diffs = []
            for group in ['missing', 'complete', 'rising']:
                s = scores.loc[season, group]
                for family in ['Ar', 'Bq']:
                    diffs.append(100 * (s[f'{family}.{head}'] / s[f'{family}.standard'] - 1))
            ax.barh(y + offset, diffs, height=.31, color=color, label=label)
            for x, pos in zip(diffs, y + offset):
                ax.text(x + (1 if x >= 0 else -1), pos, f'{x:+.1f}%', color=color, size=10,
                        va='center', ha='left' if x >= 0 else 'right')
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks(y, ['Small', 'Wide'] * 3, fontsize=10, color=grey)
        ax.tick_params(length=0)
    axes[0].legend(ncols=2, loc='lower left', bbox_to_anchor=(-.49, 1.11), frameon=False, fontsize=11)
    for pos, label in zip([6.5, 4, 1.5], ['Any gaps', 'All four weeks\navailable', 'Rising among\ncomplete reports']):
        axes[0].text(-.46, pos, label, transform=axes[0].get_yaxis_transform(), color=navy,
                     va='center', size=10.5, weight='bold')
    notes = [
        'Groups use the last four admission weeks at each state’s deadline. Rising means a ≥20% increase between fortnight totals after adding one to each.',
        'October–May forecasts for states and DC, horizons 0–3 weeks. Each mixture combines eight fits. The replay keeps archive gaps and adjusts reports with trees.',
        'Each model trained on the other three seasons in 2022–26 using simulated preliminary histories and finalized flu admissions and emergency visit shares.',
        'The small model used tree-adjusted training inputs and a peak loss. The wide model used neighboring states and reconstructed four recent weeks.',
        'Both perturbed training dates by up to 35 days and masked the latest week 10% of the time. The 2024–25 comparison includes a later training season.',
    ]
    for i, note in enumerate(notes):
        fig.text(.04, .203 - .033 * i, note, size=9.6, color=grey)
    fig.savefig(root / 'flu-archive.png', dpi=155, bbox_inches='tight', pad_inches=.28)


if __name__ == '__main__':
    main()

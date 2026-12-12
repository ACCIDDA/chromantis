"""Plot the state_mixtures.py --independent rp11-joint-inputs CSV."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


def comparison(table):
    t = table[table.window == 'Oct–May'].copy()
    assert len(t) == 36 and t.members.eq(8).all() and t.archive_fills.all() and t.tree_adjusted.all()
    assert t.decoder.eq('quantile').all() and t.network.str.endswith('.independent').all()
    t['model'] = t.encoder + '-' + t.spatial
    order = pd.MultiIndex.from_product([['flu', 'covid', 'rsv'],
                                        ['mlp-neighbors', 'mlp-national_broadcast', 'gru-national_broadcast']])
    def matrix(metric, own):
        frame = t[t.own_history_only == own].pivot(index=['disease', 'model'], columns='season', values=metric)
        a = frame.loc[order, ['2024-2025', '2025-2026']].to_numpy()
        assert np.isfinite(a).all() and (a > 0).all()
        return np.column_stack([a, a.mean(1)])
    for metric in ('tasks', 'peak_tasks'):
        assert np.array_equal(matrix(metric, True), matrix(metric, False))
    return [100 * (matrix(metric, True) / matrix(metric, False) - 1) for metric in ('wis', 'peak_wis')]


def draw(table, output):
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.32, right=.975, top=.76, bottom=.29, wspace=.12)
    navy, grey = '#15364c', '#435c70'
    fig.text(.035, .933, 'Do forecasts improve when the network sees only its own disease?',
             weight='bold', color=navy, size=17)
    fig.text(.035, .88, 'Change in weighted interval score for log(1 + admissions) relative to using all three diseases. States and DC, October–May, horizons 0–3.',
             color=grey, size=10.5)
    fig.text(.035, .834, 'Negative values favor one disease', color='#006b60', weight='bold', size=11)
    fig.text(.405, .834, 'Positive values favor all three', color='#a43d20', weight='bold', size=11)
    colors = LinearSegmentedColormap.from_list('score', ['#006b60', '#f5f6f6', '#a43d20'])
    for ax, values, title in zip(axes, comparison(table), ['All forecast weeks', 'Within 14 days of each state’s peak']):
        ax.set_title(title, size=12.5, weight='bold', color=navy, pad=10)
        ax.imshow(values, cmap=colors, vmin=-25, vmax=25, aspect='auto')
        ax.set_xticks(range(3), ['2024–25', '2025–26', 'Equal weight'])
        ax.set_yticks([])
        ax.tick_params(length=0, pad=6, colors=grey)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            ax.text(j, i, f'{value:+.1f}%', ha='center', va='center',
                    weight='bold' if j == 2 else 'normal', color='white' if abs(value) >= 14 else navy)
        for y in (2.5, 5.5):
            ax.axhline(y, color='white', lw=4)
        ax.spines[:].set_visible(False)
    for i, disease in enumerate(['Flu', 'COVID-19', 'RSV']):
        axes[0].text(-.86, 3*i+1, disease, va='center', transform=axes[0].get_yaxis_transform(),
                     weight='bold', size=11.5, color=navy)
        for j, model in enumerate(['Neighbor MLP', 'National MLP', 'National GRU']):
            axes[0].text(-.04, 3*i+j, model, va='center', ha='right',
                         transform=axes[0].get_yaxis_transform(), size=10, color=grey)
    notes = [
        'Each forecast combines eight direct quantile models trained separately by disease on three of the four seasons from 2022–23 through 2025–26.',
        'Models learned finalized admissions and emergency visit shares. We hid the two other diseases’ histories in the neural network during training and evaluation.',
        'The feedforward networks (MLP) used simulated reporting errors. The neighbor model also hid each location’s latest week with 10% probability in training.',
        'The recurrent network (GRU) used simulated errors 25% of the time. Reporting corrections could still use all diseases in both versions of each model.',
        'Wednesday archives include gaps filled from later data. Only the 2025–26 evaluation used exclusively earlier training seasons. RSV admission labels begin in November 2024.',
    ]
    for i, note in enumerate(notes):
        fig.text(.035, .198 - i*.037, note, color=grey, size=9.4)
    fig.savefig(output, dpi=155, bbox_inches='tight', pad_inches=.24)


if __name__ == '__main__':
    folder = Path('output/resp-20261211')
    draw(pd.read_csv(folder / 'resp-inputs.csv'), folder / 'resp-inputs.png')

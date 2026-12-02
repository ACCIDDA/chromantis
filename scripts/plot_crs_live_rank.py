"""Plot the COVID/RSV live replay (scripts/crs_live_rank.py output): WIS by reference date and forecast level.

    .venv/bin/python scripts/plot_crs_live_rank.py output/crs-live-rank LABEL=model ... --out FILE.png
Each LABEL=model maps a model name in the tables (candidate label or Hub model) to a legend text.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('models', nargs='+', help='model=legend text')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    names = dict(m.split('=', 1) for m in a.models)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    for i, p in enumerate(['covid', 'rsv']):
        by = pd.read_csv(Path(a.root) / p / 'hosp-by-reference-date.csv', index_col=0)
        ratio = pd.read_csv(Path(a.root) / p / 'hosp-median-over-truth.csv', index_col=[0, 1])
        for m, label in names.items():
            if m in by.index:
                ax[i, 0].plot(pd.to_datetime(by.columns), by.loc[m], marker='o', label=label)
            if m in ratio.index.get_level_values(0):
                r = ratio.loc[m]
                ax[i, 1].plot(pd.to_datetime(r.index), r['2'] if '2' in r else r.iloc[:, -1], marker='o', label=label)
        ax[i, 0].set(title=f'{p.upper()}: mean WIS of log(1+admissions), states and DC (lower is better)', ylabel='WIS')
        ax[i, 1].axhline(1, color='k', lw=.8)
        ax[i, 1].set(title=f'{p.upper()}: median / truth, sum over states, 2 weeks ahead (1 = right level)', ylabel='ratio')
        for x in ax[i]:
            x.set_xlabel('reference date')
            x.tick_params(axis='x', rotation=30)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(a.out)


if __name__ == '__main__':
    main()

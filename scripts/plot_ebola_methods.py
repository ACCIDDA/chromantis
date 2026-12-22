"""Compare hub files for one BDBV round, same nowcast, different forecast steps: median and 90% interval
per method, with the counts reported in the round's release, for the country and the main provinces.

    .venv/bin/python scripts/plot_ebola_methods.py OUT.png RELEASE LABEL=FILE [LABEL=FILE ...]
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from score_ebola_hub import HUB

COLORS = ['#8a8984', '#2a78d6', '#eb6834', '#1baa9c']
PANELS = [('CD', 'DRC (national)'), ('CD-NK', 'Nord-Kivu'), ('CD-IT', 'Ituri'), ('CD-HU', 'Haut-Uele')]


def main():
    out, release, pairs = sys.argv[1], sys.argv[2], [a.split('=', 1) for a in sys.argv[3:]]
    t = pd.read_csv(HUB / 'target-data/time-series.csv')
    t = t[t.as_of == release]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, (loc, title) in zip(axes, PANELS):
        o = t[(t.location == loc) & (t.target_end_date >= '2026-09-01')]
        ax.plot(pd.to_datetime(o.target_end_date), o.observation, 'o-', color='#0b0b0b', ms=3, lw=1.2, label=f'Reported, {release} release')
        for (label, f), c in zip(pairs, COLORS):
            d = pd.read_csv(f)
            g = d[d.location == loc].groupby('target_end_date').value
            w = pd.to_datetime(g.median().index)
            ax.fill_between(w, g.quantile(.05), g.quantile(.95), color=c, alpha=.13, lw=0)
            ax.plot(w, g.median(), color=c, lw=2, label=f'{label}: median, 90%')
        ref = pd.Timestamp(d.reference_date.iloc[0]) - pd.Timedelta(weeks=1)
        ax.axvline(ref, color='#52514e', ls=':', lw=.8)
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#e4e3df', lw=.8)
        ax.tick_params(axis='x', labelrotation=45, labelsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('Confirmed cases per onset week')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(pairs) + 1, frameon=False, fontsize=9)
    fig.suptitle('Same nowcast (left of the dotted line = last data week), different 4-week forecasts', x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    main()

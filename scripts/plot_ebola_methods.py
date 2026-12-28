"""Compare hub files for one BDBV round, same nowcast, different forecast steps: median and 90% interval
per method, with the counts reported in the round's release, for the country and the main provinces.

    .venv/bin/python scripts/plot_ebola_methods.py OUT.png RELEASE LABEL=FILE [LABEL=FILE ...]

A label starting with `~` (another team's file) is drawn as a thin median line without interval; files with
sample rows are summarised from the samples, others from their 0.5 quantile.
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
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6))
    for ax, (loc, title) in zip(axes, PANELS):
        o = t[(t.location == loc) & (t.target_end_date >= '2026-09-01')]
        ax.plot(pd.to_datetime(o.target_end_date), o.observation, 'o-', color='#0b0b0b', ms=3, lw=1.2, label=f'Reported, {release} release')
        ours = [p for p in pairs if not p[0].startswith('~')]
        others = [p for p in pairs if p[0].startswith('~')]
        for k, (label, f) in enumerate(others):
            d = pd.read_csv(f)
            d = d[d.location == loc]
            med = (d[d.output_type == 'sample'].groupby('target_end_date').value.median() if (d.output_type == 'sample').any()
                   else d[(d.output_type == 'quantile') & (d.output_type_id.astype(float) == .5)].set_index('target_end_date').value)
            ax.plot(pd.to_datetime(med.index), med.values, color=plt.cm.tab10(k % 10), lw=1, ls='--', alpha=.8, label=label[1:])
        for (label, f), c in zip(ours, COLORS):
            d = pd.read_csv(f)
            g = d[(d.location == loc) & (d.output_type == 'sample')].groupby('target_end_date').value
            w = pd.to_datetime(g.median().index)
            ax.fill_between(w, g.quantile(.05), g.quantile(.95), color=c, alpha=.13, lw=0)
            ax.plot(w, g.median(), color=c, lw=2, label=f'{label}: median, 90%')
        ref = pd.Timestamp(pd.read_csv(ours[0][1]).reference_date.iloc[0]) - pd.Timedelta(weeks=1)
        ax.axvline(ref, color='#52514e', ls=':', lw=.8)
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#e4e3df', lw=.8)
        ax.tick_params(axis='x', labelrotation=45, labelsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('Confirmed cases per onset week')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.suptitle('Same nowcast (left of the dotted line = last data week), different 4-week forecasts', x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, .05 + .025 * ((len(pairs) + 4) // 4), 1, 1))
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    main()

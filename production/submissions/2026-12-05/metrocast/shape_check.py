"""Does our 5 Dec MetroCast ED forecast fall by week 3 where the newest data still rise? Ours against the other teams.

For each file and location: median at week 0 (5 Dec) and week 3 (26 Dec) over the samples; 'falls' = week-3 median
below week-0 median. Also week-3 median / last observation. The data side: each location's newest-week growth
(28 Nov / 21 Nov) from the Hub's 2 Dec target data. Peers are the files in open Hub PRs at the time of the run.
Usage: python shape_check.py LABEL=FILE [LABEL=FILE ...]   (our files; peers read from OTHERS)
Writes shape-by-model.csv, shape-by-location.csv and shape-check.pdf in the current folder.
"""
import glob, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HUB = '../../../hubs/flu-metrocast'
OTHERS = '../../../output/2026-12-02/metrocast/others'
W0, W3 = pd.Timestamp('2026-12-05'), pd.Timestamp('2026-12-26')
T = 'Flu ED visits pct'

t = pd.read_csv(f'{HUB}/target-data/latest-data.csv').query('target == @T')
t['date'] = pd.to_datetime(t.target_end_date)
o = t.pivot_table(index='location', columns='date', values='observation').sort_index(axis=1)
last = o.ffill(axis=1).iloc[:, -1]
growth = o[pd.Timestamp('2026-11-28')] / o[pd.Timestamp('2026-11-21')]

def medians(f):
    d = pd.read_parquet(f).query('target == @T'); d['date'] = pd.to_datetime(d.target_end_date)
    m = d[d.date.isin([W0, W3])].groupby(['location', 'date']).value.median().unstack()
    return m.dropna()

ours = dict(a.split('=', 1) for a in sys.argv[1:])
files = {**ours, **{f.split('2026-12-05-')[-1][:-8]: f for f in sorted(glob.glob(f'{OTHERS}/2026-12-05-*.parquet'))}}
M = {k: medians(f) for k, f in files.items()}
peers = [k for k in M if k not in ours and k != 'epiENGAGE-baseline']

rows = []
for k, m in M.items():
    falls = m[W3] < m[W0]
    r3 = m[W3] / last.reindex(m.index)
    up = growth.reindex(m.index) > 1.05
    rows.append(dict(model=k, ours=k in ours, locations=len(m), falls_by_week3=int(falls.sum()),
                     falls_where_newest_week_rose_5pct=int((falls & up).sum()), locations_newest_week_rose_5pct=int(up.sum()),
                     week3_below_last_obs=int((r3 < 1).sum()), median_week3_over_last_obs=round(r3.median(), 2)))
tab = pd.DataFrame(rows).set_index('model')
tab.to_csv('shape-by-model.csv')

# peer median of medians, per location
pm = pd.concat({k: M[k][W3] / M[k][W0] for k in peers}, axis=1)
loc = pd.DataFrame({'last_obs': last, 'newest_week_growth': growth, 'peer_median_w3_over_w0': pm.median(1),
                    'peers_falling': (pm < 1).sum(1), 'peers': pm.notna().sum(1)})
for k in ours: loc[f'{k}_w3_over_w0'] = M[k][W3] / M[k][W0]
loc.to_csv('shape-by-location.csv')

pd.set_option('display.width', 200)
print(f'Hub data of 2 Dec: newest week (28 Nov vs 21 Nov) rose >5% in {(growth > 1.05).sum()} of {growth.notna().sum()} '
      f'locations, fell >5% in {(growth < 0.95).sum()}; median growth {growth.median():.2f}')
print(tab.to_string())
print(f'Peer median (of {len(peers)} models, baseline excluded) falls by week 3 in {(loc.peer_median_w3_over_w0 < 1).sum()} of {loc.peer_median_w3_over_w0.notna().sum()} locations')

meta = pd.read_csv(f'{HUB}/auxiliary-data/locations.csv').drop_duplicates('location').set_index('location')
with PdfPages('shape-check.pdf') as pdf:
    fig, ax = plt.subplots(figsize=(10, 6))
    order = list(ours) + peers + ['epiENGAGE-baseline']
    data = [np.log2((M[k][W3] / M[k][W0]).values) for k in order if k in M]
    ax.boxplot(data, orientation="horizontal", tick_labels=[k for k in order if k in M]); ax.axvline(0, color='k', lw=.8)
    ax.set_xlabel('log2( week-3 median / week-0 median ), one point per location  (left of 0 = forecast falls)')
    ax.set_title('5 Dec MetroCast flu ED %: shape of each model\'s median forecast, week 0 (5 Dec) to week 3 (26 Dec)')
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    for k in ours:
        fig, ax = plt.subplots(figsize=(8, 7))
        x, y = loc.peer_median_w3_over_w0, loc[f'{k}_w3_over_w0']
        sc = ax.scatter(x, y, c=np.log2(loc.newest_week_growth), cmap='coolwarm', vmin=-0.6, vmax=0.6, s=25)
        ax.axhline(1, color='k', lw=.6); ax.axvline(1, color='k', lw=.6); ax.plot([0.3, 3], [0.3, 3], 'k:', lw=.6)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Median of other models: week-3 / week-0 median'); ax.set_ylabel(f'{k}: week-3 / week-0 median')
        plt.colorbar(sc, label='log2 newest-week growth (28 Nov / 21 Nov), red = rising')
        ax.set_title(f'{k} vs other teams, per location (5 Dec reference date)')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    # trajectories, every location: last 10 weeks observed, our medians and peers' medians
    full = {k: pd.read_parquet(f).query('target == @T') for k, f in files.items()}
    for k in full: full[k]['date'] = pd.to_datetime(full[k].target_end_date)
    fm = {k: d[d.date <= W3].groupby(['location', 'date']).value.median() for k, d in full.items()}
    locs = list(o.index)
    for i in range(0, len(locs), 12):
        fig, axs = plt.subplots(3, 4, figsize=(16, 10)); axs = axs.ravel()
        for a, l in zip(axs, locs[i:i + 12]):
            h = o.loc[l].dropna().iloc[-10:]; a.plot(h.index, h.values, 'ko-', ms=3, label='observed')
            for p in peers:
                if l in fm[p].index.get_level_values(0): s = fm[p].loc[l]; a.plot(s.index, s.values, color='0.7', lw=1)
            for j, q in enumerate(ours):
                if l in fm[q].index.get_level_values(0): s = fm[q].loc[l]; a.plot(s.index, s.values, color=f'C{j}', lw=2, label=q)
            a.set_title(f"{meta.loc[l, 'location_name'] if l in meta.index else l} ({l})", fontsize=8); a.tick_params(labelsize=6)
            a.set_xlim(pd.Timestamp('2026-09-20'), W3 + pd.Timedelta(days=3))
        for a in axs[len(locs[i:i + 12]):]: a.axis('off')
        axs[0].legend(fontsize=6); fig.suptitle('Flu ED %: observed (black), other teams\' medians (gray), ours (color)')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

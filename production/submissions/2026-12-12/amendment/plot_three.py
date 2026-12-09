"""Three lines per location for 12 Dec: amended, not amended (masked A without calendar, half trees, as run) and the median of the other Hub models
(merged files plus open pull requests, FluSight-baseline and FluSight-ensemble excluded).
Medians with dots, observed Hub target data in black; admissions on the left, ED share on the right."""
import glob
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-09'
A = 'production/submissions/2026-12-12/amendment'
loc = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('location')
def med(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[d.target.isin(['wk inc flu hosp', 'wk inc flu prop ed visits']) & (d.output_type == 'quantile') & d.horizon.between(0, 3)]
    d = d[d.output_type_id.astype(float).round(3) == 0.5]
    return d.assign(date=pd.to_datetime(d.target_end_date))[['location', 'target', 'date', 'value']]
peer = [med(f) for f in glob.glob(f'{H}/model-output/*/2026-12-12-*') + glob.glob(f'{O}/pending/*/2026-12-12-*')
        if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble', 'FluSight-baseline')]
import os
NEW = os.environ.get('NEW'); NEWLAB = os.environ.get('NEWLAB', 'Amended'); OUT = os.environ.get('OUT', f'{A}/2026-12-12-flusight-amended-vs-not-vs-other-models.pdf')
F = {NEWLAB: med(NEW or f'{A}/2026-12-12-ACCIDDA-Chromantis.csv'),
     'No calendar, half trees, as run': med(f'{O}/combined-masked-a-cal0-cs050-20261202/2026-12-12-ACCIDDA-Chromantis.csv'),
     f'Median of the {len(peer)} other models': pd.concat(peer).groupby(['location', 'target', 'date']).value.median().reset_index()}
col = dict(zip(F, ['C3', 'C0', '0.35']))
obs = {'wk inc flu hosp': pd.read_csv(f'{H}/target-data/target-hospital-admissions.csv', dtype={'location': str}),
       'wk inc flu prop ed visits': pd.read_csv(f'{H}/target-data/target-ed-visits-prop.csv', dtype={'location': str})}
for o in obs.values(): o['date'] = pd.to_datetime(o.date)
choice = pd.read_csv(f'{A}/decision-flusight.csv', index_col=0).final.to_dict()
order = ['US'] + sorted(l for l in F[NEWLAB].location.unique() if l != 'US')
with PdfPages(OUT) as pdf:
    for i in range(0, len(order), 4):
        fig, axes = plt.subplots(4, 2, figsize=(8.5, 11))
        for r, l in enumerate(order[i:i + 4]):
            ab = loc.loc[l, 'abbreviation']
            for c, t in enumerate(['wk inc flu hosp', 'wk inc flu prop ed visits']):
                ax = axes[r, c]; scale = 100 if c else 1
                o = obs[t][(obs[t].location == l) & (obs[t].date >= '2026-09-01')].sort_values('date')
                ax.plot(o.date, o.value * scale, 'k.-', ms=3, lw=1, label='observed')
                for k, d in F.items():
                    d = d[(d.location == l) & (d.target == t)].sort_values('date')
                    ax.plot(d.date, d.value * scale, '-o', color=col[k], ms=3, lw=1.6 if k == NEWLAB else 1.2, label=k)
                ax.set_title(f"{loc.loc[l, 'location_name']} ({ab}): {'admissions' if c == 0 else '% ED visits'}"
                             + (f" - used: {choice.get(ab, 'masked A')}" if c == 0 and not NEW else ''), fontsize=8)
                ax.tick_params(labelsize=7); ax.set_ylim(0, None)
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
        for ax in axes.flat[2 * len(order[i:i + 4]):]: ax.axis('off')
        axes[0, 0].legend(fontsize=6, loc='upper left')
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print('done', len(peer))

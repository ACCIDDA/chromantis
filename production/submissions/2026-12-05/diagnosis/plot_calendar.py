"""US flu admissions: masked A (240 fits, nowcast correction off) on the 2 Dec 2026 reports with the networks' calendar inputs
shifted, against the other teams' median. Same fits, same reports; only the date the networks are told changes."""
import glob, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd
H, O = 'production/hubs/FluSight-forecast-hub', 'production/output/2026-12-02'
C = f'{O}/candidates'
def us(f):
    d = pd.read_parquet(f) if f.endswith('parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    d['output_type_id'] = d.output_type_id.astype(str); d['location'] = d.location.astype(str)
    d = d[(d.target == 'wk inc flu hosp') & (d.output_type == 'quantile') & (d.location == 'US')]
    d = d[d.horizon.between(0, 3) & (d.output_type_id.astype(float).round(3) == 0.5)]
    return d.assign(date=pd.to_datetime(d.target_end_date)).set_index('date').value.sort_index()
peer = [us(f) for f in glob.glob(f'{H}/model-output/*/2026-12-05-*') + glob.glob(f'{O}/pending/*/2026-12-05-*')
        if f.split('/')[-2] not in ('ACCIDDA-Chromantis', 'FluSight-ensemble', 'FluSight-baseline')]
o = pd.read_csv(f'{H}/target-data/target-hospital-admissions.csv', dtype={'location': str}); o['date'] = pd.to_datetime(o.date)
o = o[(o.location == 'US') & (o.date >= '2026-09-15')].set_index('date').value
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(o.index, o, 'k.-', label='observed (Hub target data, 2 Dec)')
ax.plot(pd.concat(peer, axis=1).median(1), '-o', color='0.4', lw=2, ms=3, label=f'other teams, median of {len(peer)}')
for f, lab, c in [('cal-56', 'calendar told: 4 Oct (8 weeks early)', '#9ecae1'), ('cal-28', 'calendar told: 4 Nov (4 weeks early)', '#4292c6'),
                  ('view', 'calendar told: 2 Dec (true date)', '#08519c'), ('cal28', 'calendar told: 30 Dec (4 weeks late)', '#d94801')]:
    ax.plot(us(f'{C}/{f}.masked-a-cs000/2026-12-05-ACCIDDA-Chromantis.csv'), '-o', color=c, ms=3, label=f'masked A, {lab}')
ax.set_title('US weekly flu admissions, medians: masked A with shifted calendar inputs (correction off)', fontsize=9)
ax.set_ylim(0, None); ax.tick_params(labelsize=7); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('production/submissions/2026-12-05/diagnosis/calendar-shift-us.png', dpi=130)

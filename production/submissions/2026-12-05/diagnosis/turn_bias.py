"""Do our models forecast an early turn during the rise in past seasons, and does the FluSight-ensemble?

Our forecasts: the flu search's 96-seed mixtures (flu-mix-fm96) of masked candidate A and of B7 refit leak-free, main problem:
2024-25 and 2025-26 each held out in turn, trained on the other seasons of 2022-23..2025-26, run on that season's archived
Wednesday reports (deployed 'corrected' view). FluSight-ensemble: the Hub's files for the same reference dates. Truth: the
season's finalized admissions stored with our forecasts. States and DC only, weekly flu admissions, Hub horizons 0 and 3.
Rising phase: the reported admissions of the last two weeks before the reference date grew > 15% in total (truth of the
two context weeks) and the state had >= 50 admissions in the last week. Forecast files copied from Longleaf (nowcast-20261113/data/experiments/flu-mix-fm96) to production/output/2026-12-02/past-forecasts."""
import glob, numpy as np, pandas as pd
M = 'production/output/2026-12-02/past-forecasts'
H = 'production/hubs/FluSight-forecast-hub'
loc = pd.read_csv(f'{H}/auxiliary-data/locations.csv', dtype=str).set_index('abbreviation').location
rows = []
for model, folder in [('masked A', 'A_masked [96 seeds]-mixture'), ('B7', 'B7 [96 seeds]-mixture')]:
    for season in ['2024-2025', '2025-2026']:
        z = np.load(f'{M}/{folder}/eval_{season}/corrected/forecasts.npz')
        q, lv, tr, td, L = z['quantiles'], z['quantile_levels'], z['truth'], z['target_dates'], z['locations']
        m = int(np.argmin(abs(lv - 0.5)))
        for i in range(q.shape[1]):
            for j, s in enumerate(L):
                rows.append(dict(model=model, season=season, ref=str(td[i, 0]), state=str(s), m0=q[m, i, 0, 0, j], m3=q[m, i, 3, 0, j],
                                 t0=tr[i, 0, 0, j], t3=tr[i, 3, 0, j]))
d = pd.DataFrame(rows)
d = d[(d.state != 'US') & np.isfinite(d.t0) & np.isfinite(d.t3)]
# Truth two weeks before horizon 0 (from the same truth array of the forecast made two weeks earlier, horizon 0).
t = d[d.model == 'masked A'][['ref', 'state', 't0']].drop_duplicates().set_index(['state', 'ref']).t0
d['prev2'] = [t.get((s, (pd.Timestamp(r) - pd.Timedelta(days=21)).strftime('%Y-%m-%d')), np.nan) for s, r in zip(d.state, d.ref)]
d['prev0'] = [t.get((s, (pd.Timestamp(r) - pd.Timedelta(days=7)).strftime('%Y-%m-%d')), np.nan) for s, r in zip(d.state, d.ref)]
d['growth2'] = d.prev0 / d.prev2  # last reported week over two weeks before (finalized values)
# FluSight-ensemble medians
ens = []
for f in glob.glob(f'{H}/model-output/FluSight-ensemble/202[45]-*.csv') + glob.glob(f'{H}/model-output/FluSight-ensemble/2026-0*.csv'):
    e = pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
    e = e[(e.target == 'wk inc flu hosp') & (e.output_type == 'quantile') & (e.output_type_id.isin(['0.5'])) & e.horizon.isin([0, 3])]
    ens.append(e.pivot_table(index=['reference_date', 'location'], columns='horizon', values='value'))
E = pd.concat(ens); E.columns = ['e0', 'e3']
inv = {v: k for k, v in loc.items()}
E = E.reset_index(); E['state'] = E.location.map(inv); E = E.rename(columns={'reference_date': 'ref'}).set_index(['ref', 'state'])[['e0', 'e3']]
d = d.join(E, on=['ref', 'state'])
rise = d[(d.growth2 > 1.15) & (d.prev0 >= 50) & d.e3.notna()]
print('rising-phase state-dates (per model):', rise.groupby('model').size().to_dict())
for k, g in rise.groupby(['model', 'season']):
    print(k, f"n={len(g)}",
          f"| forecast wk3<wk0: ours {np.mean(g.m3 < g.m0):.0%}, ensemble {np.mean(g.e3 < g.e0):.0%}, truth {np.mean(g.t3 < g.t0):.0%}",
          f"| median wk3 / truth wk3: ours {np.median(g.m3 / g.t3):.2f}, ensemble {np.median(g.e3 / g.t3):.2f}",
          f"| median wk3/wk0: ours {np.median(g.m3 / g.m0):.2f}, ensemble {np.median(g.e3 / g.e0):.2f}, truth {np.median(g.t3 / g.t0):.2f}")
# Does a faster recent rise make our forecast turn more? Slope of log(wk3/wk0) on log(growth2), rising phase.
for k, g in rise.groupby('model'):
    x = np.log(g.growth2); 
    for nm, y in [('ours', np.log(g.m3 / g.m0)), ('ensemble', np.log(g.e3 / g.e0)), ('truth', np.log(g.t3 / g.t0))]:
        b = np.polyfit(x, y, 1)[0]; print(k, nm, f'slope of log(wk3/wk0) on log(2-week growth): {b:+.2f}')
d.to_csv('production/submissions/2026-12-05/diagnosis/turn-bias-past.csv', index=False)

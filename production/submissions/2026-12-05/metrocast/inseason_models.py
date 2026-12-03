"""In-season record (context only, not a selection criterion): WIS at weeks 0-3 of the two saved ED models,
4-week r010_c08 ('winner/') and full-season full_season_finalist_1 ('fullseason/'), for every past reference
date, scored on the Hub's 2 Dec target data (latest revised). WIS from 100 samples at the 23 Hub quantiles,
natural scale (ED %), on the cells both models and the observations cover. Lower is better."""
import glob
import numpy as np, pandas as pd
L = np.array([.01, .025] + [round(x, 2) for x in np.arange(.05, .951, .05)] + [.975, .99])
def wis(q, y):   # 2 x mean pinball loss over the 23 levels
    return (2 * ((y[:, None] < q) - L) * (q - y[:, None])).mean(1)
t = pd.read_csv('../../../hubs/flu-metrocast/target-data/latest-data.csv').query("target == 'Flu ED visits pct'")
obs = t.set_index(['location', 'target_end_date']).observation
rows = []
for ref in ['2026-10-31', '2026-11-07', '2026-11-14', '2026-11-21', '2026-11-28']:
    for k, pat in [('4-week', f'../../{ref}/metrocast/winner/{ref}-ACCIDDA-Chromantis.parquet'),
                   ('full-season', f'../../{ref}/metrocast/fullseason/{ref}-ACCIDDA-Chromantis-fullseason.parquet')]:
        d = pd.read_parquet(glob.glob(pat)[0]); d['target_end_date'] = pd.to_datetime(d.target_end_date).dt.strftime('%Y-%m-%d')
        d['h'] = (pd.to_datetime(d.target_end_date) - pd.Timestamp(ref)).dt.days // 7
        d = d[d.h.between(0, 3)]
        q = d.groupby(['location', 'target_end_date', 'h']).value.quantile(L).unstack()
        y = obs.reindex(q.index.droplevel('h'))
        ok = y.notna().to_numpy()
        s = pd.Series(wis(q.to_numpy()[ok], y.to_numpy()[ok]), index=q.index[ok])
        med = d.groupby(['location', 'target_end_date', 'h']).value.median().reindex(q.index[ok])
        rows.append(pd.DataFrame({'ref': ref, 'model': k, 'wis': s, 'bias': np.log(med / y.to_numpy()[ok])}))
x = pd.concat(rows).reset_index()
x = x[x.groupby(['ref', 'location', 'target_end_date', 'h']).model.transform('nunique') == 2]
print('Mean WIS (ED %), weeks 0-3, same cells; and median log(forecast median / observed) (negative = too low)')
print(x.pivot_table(index='h', columns='model', values='wis', aggfunc='mean').round(3).join(
      x.pivot_table(index='h', columns='model', values='bias', aggfunc='median').round(2), rsuffix=' bias').to_string())
print(x.pivot_table(index='ref', columns='model', values='wis', aggfunc='mean').round(3).to_string())

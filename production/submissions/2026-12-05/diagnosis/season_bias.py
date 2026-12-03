"""This season so far: median / truth by horizon for our submitted files and the FluSight-ensemble (states + DC, Hub target data
of 2 Dec 2026). Our submitted model changed: B7 / Bes until 21 Nov, masked A (amended) on 28 Nov."""
import glob, numpy as np, pandas as pd
H = 'production/hubs/FluSight-forecast-hub'
t = pd.read_csv(f'{H}/target-data/target-hospital-admissions.csv', dtype={'location': str}); t['date'] = t.date.astype(str)
T = t.set_index(['date', 'location']).value
rows = []
for m in ['ACCIDDA-Chromantis', 'FluSight-ensemble']:
    for f in sorted(glob.glob(f'{H}/model-output/{m}/2026-1*.csv')):
        d = pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
        d = d[(d.target == 'wk inc flu hosp') & (d.output_type_id == '0.5') & ~d.location.isin(['US', '72'])]
        d['truth'] = [T.get((e, l), np.nan) for e, l in zip(d.target_end_date, d.location)]
        d = d[d.truth >= 10]; d['model'] = m; rows.append(d)
d = pd.concat(rows); d['lr'] = np.log(d.value / d.truth)
x = d.groupby(['reference_date', 'horizon', 'model']).lr.median().unstack().round(2)
print('median log(forecast median / truth), states+DC (negative = too low):'); print(x.unstack('horizon').to_string())

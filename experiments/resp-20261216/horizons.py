"""Score fixed blends and external benchmarks on identical archived state/DC tasks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live-20261216'))
from matched import KEYS, LEVELS, MODELS, REFS, ROOT, fitted, live, metrics

OUT = Path('output/resp-20261216')


def external(model):
    folder = Path('production/hubs/FluSight-forecast-hub/model-output') / model
    frame = pd.concat(pd.read_csv(folder / f'{ref.date()}-{model}.csv', dtype={'location': str}) for ref in REFS)
    rows = frame[(frame.output_type == 'quantile') & (frame.target == 'wk inc flu hosp') & frame.horizon.between(0, 3)].copy()
    rows.output_type_id = rows.output_type_id.astype(float)
    return rows.pivot(index=KEYS, columns='output_type_id', values='value')[LEVELS].dropna()


def compare(hub, archive):
    q, obs = fitted(hub, ROOT / 'heldout') if archive else live(hub)
    a, b = q['b7' if hub == 'flusight' else hub], q[MODELS[hub][1]]
    assert a.index.equals(b.index)
    fields = a.index.to_frame(index=False)
    h = ((pd.to_datetime(fields.target_end_date) - pd.to_datetime(fields.reference_date)).dt.days // 7).to_numpy()
    for near, far in [(.5, .5), (.5, .75), (.5, 1.), (.75, .5)]:
        v = a + (b - a).mul(np.where(h >= 2, far, near), axis=0)
        hosp = fields.target.str.endswith('hosp').to_numpy()
        v.loc[hosp] = np.floor(v.loc[hosp] + .5)
        q[f'new-{near:g}-{far:g}'] = v
    if hub == 'flusight' and not archive:
        for model in ['NAU-ABERT', 'LUcompUncertLab-puca', 'FluSight-ensemble']:
            q[model] = external(model)
    common = q['submitted' if not archive else hub].index
    for frame in q.values():
        common = common.intersection(frame.index)
    if archive and hub == 'covid':
        # Match the last six weeks of each nine-week window to the filed COVID dates.
        dates = sorted(common.get_level_values('reference_date').unique())
        common = common[common.get_level_values('reference_date').isin([d for i, d in enumerate(dates) if i % 9 >= 3])]
    scores = pd.concat([metrics(frame.loc[common], obs, name) for name, frame in q.items()])
    scores = scores[(scores.location != 'US') & scores.target.str.endswith('hosp')].copy()
    assert scores.groupby(KEYS).model.nunique().eq(len(q)).all()
    scores['hub'] = hub
    scores['fall'] = scores.reference_date.str[:4]
    scores['evaluation'] = 'held-out season' if archive else '2026-27 replay and filings'
    return scores


def main():
    scores = pd.concat(compare(hub, archive) for hub in MODELS for archive in [True, False])
    cols = ['hub', 'evaluation', 'fall', 'model', 'h']
    summary = pd.concat([scores, scores.assign(h='all')]).groupby(cols).agg(
        n=('wis', 'size'), wis=('wis', 'mean'), logwis=('logwis', 'mean'), coverage90=('c90', 'mean'))
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / 'admissions-by-horizon.csv')
    print(summary.xs(('flusight', '2026-27 replay and filings', '2026'), level=cols[:3]).logwis.unstack().round(4))


if __name__ == '__main__':
    main()

"""Where would the COVID/RSV candidates have ranked among this season's Hub models? (2 December 2026)

Post-selection check only: the drafts of experiments/covid-rsv-search-20261124 were chosen on 2022-23..2025-26 without
any 2026-27 data; this scores them once, afterwards, at the user's request, beside the fits actually submitted.

Candidate forecasts come from scripts/replay_release.py: each release's saved fits run on every 2026-27 Wednesday
report as production would (trees times a given strength, `corrected` view), combined as an equal-weight mixture over
recipes and seeds (scripts/flu_live_rank.candidate). They are added as more models to every Hub model-output file for the
same reference dates. Truth: the Hub's oracle-output (latest data). Scores: WIS of log(1 + admissions) for admissions,
natural-scale WIS x 1e4 for ED share; ranking by pairwise relative WIS against the Hub baseline (lower is better).

    PYTHONPATH=src .venv/bin/python scripts/crs_live_rank.py --pathogen covid \
        --candidate "Draft blend=crs-live-covid-blend-full-T+...:T,S,Ah.neighbors,..."
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from flu_live_rank import candidate, pairwise, wis_long

HUBS = {'covid': ('production/hubs/covid19-forecast-hub', 'CovidHub'),
        'rsv': ('production/hubs/rsv-forecast-hub', 'RSVHub')}
TARGETS = {'hosp': ('wk inc {p} hosp', 'nhsn_{p}_admissions'), 'ed': ('wk inc {p} prop ed visits', 'nssp_{p}_proportion')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pathogen', choices=list(HUBS), required=True)
    ap.add_argument('--candidate', action='append', required=True, help='LABEL=exp1+exp2:recipe,recipe,...')
    ap.add_argument('--target', choices=list(TARGETS), default='hosp')
    ap.add_argument('--out', default='output/crs-live-rank')
    ap.add_argument('--since', default='2026-10-01', help='first reference date scored (e.g. our first submission)')
    a = ap.parse_args()
    hub, prefix = Path(HUBS[a.pathogen][0]), HUBS[a.pathogen][1]
    hub_target, channel = (s.format(p=a.pathogen) for s in TARGETS[a.target])
    loc = pd.read_csv(hub / 'auxiliary-data/locations.csv', dtype=str)
    to_fips = dict(zip(loc.abbreviation, loc.location))
    cands = pd.concat([candidate(c, channel, to_fips) for c in a.candidate])
    cands = cands[cands.reference_date >= a.since]
    refs = sorted(cands.reference_date.unique())
    hubdf = []
    for ref in refs:
        for f in glob.glob(str(hub / 'model-output' / '*' / f'{ref}-*')):
            d = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f, dtype={'location': str, 'output_type_id': str})
            d = d[(d.target == hub_target) & (d.output_type == 'quantile') & (d.horizon.between(0, 3))].copy()
            if d.empty:
                continue
            d['model'] = Path(f).parent.name
            d['reference_date'] = d.reference_date.astype(str).str[:10]
            d['level'] = d.output_type_id.astype(float).round(3)
            hubdf.append(d[['model', 'reference_date', 'horizon', 'location', 'level', 'value']])
    allf = pd.concat([pd.concat(hubdf), cands])
    allf['level'] = allf.level.round(3)
    o = pd.read_parquet(hub / 'target-data' / 'oracle-output.parquet')
    o = o[(o.target == hub_target)].drop_duplicates(['location', 'target_end_date'])
    truth = o.assign(date=o.target_end_date.astype(str).str[:10]).set_index(['date', 'location']).oracle_value
    allf['target_end_date'] = (pd.to_datetime(allf.reference_date) + pd.to_timedelta(7 * allf.horizon, 'D')).dt.strftime('%Y-%m-%d')
    allf['truth'] = [truth.get((d, l), np.nan) for d, l in zip(allf.target_end_date, allf.location)]
    allf = allf.dropna(subset=['truth', 'value'])
    nq = allf.groupby(['model', 'reference_date', 'horizon', 'location'])['level'].transform('count')
    allf = allf[nq == 23]
    med = allf[(allf.level == 0.5) & (allf.location != 'US')].groupby(['model', 'reference_date', 'horizon'])[['value', 'truth']].sum()
    if a.target == 'hosp':
        allf['value'], allf['truth'] = np.log1p(allf.value.clip(lower=0)), np.log1p(allf.truth)
    else:
        allf['value'], allf['truth'] = allf.value * 1e4, allf.truth * 1e4
    scores = wis_long(allf)
    out = Path(a.out) / (a.pathogen if a.since == '2026-10-01' else f'{a.pathogen}-since-{a.since}')
    out.mkdir(parents=True, exist_ok=True)
    print(f'Truth: oracle-output to {truth.index.get_level_values(0).max()}; reference dates {refs[0]}..{refs[-1]}; '
          f'{scores.model.nunique()} models; {"WIS of log(1+admissions)" if a.target == "hosp" else "WIS of ED share x 1e4"}')
    ours = [c.split('=')[0] for c in a.candidate] + ['ACCIDDA-Chromantis', f'{prefix}-ensemble', f'{prefix}-baseline']
    for geo, sel in (('states_dc + US', scores), ('states_dc', scores[scores.location != 'US'])):
        r = pairwise(sel, f'{prefix}-baseline')
        r.to_csv(out / f'{a.target}-{geo.replace(" + ", "_").replace(" ", "")}.csv')
        print(f'\n== {geo}: {len(r)} models ranked; top 10 and ours')
        print(r.head(10).round(3).to_string())
        print(r.loc[[m for m in ours if m in r.index]].round(3).to_string())
    st = scores[(scores.location != 'US') & scores.model.isin(ours)]
    by = st.groupby(['model', 'reference_date']).wis.mean().unstack()
    by.to_csv(out / f'{a.target}-by-reference-date.csv')
    print('\nMean WIS by reference date (states and DC, tasks each model covers):')
    print(by.round(3).to_string())
    print('\nMean WIS by horizon (states and DC):')
    print(st.groupby(['model', 'horizon']).wis.mean().unstack().round(3).to_string())
    lv = med.loc[[m for m in ours if m in med.index.get_level_values(0)]]
    ratio = (lv.value / lv.truth).unstack('horizon')
    ratio.to_csv(out / f'{a.target}-median-over-truth.csv')
    print('\nSum over states of the median / sum of truth, by reference date and horizon (1 = right level):')
    print(ratio.round(2).to_string())


if __name__ == '__main__':
    main()

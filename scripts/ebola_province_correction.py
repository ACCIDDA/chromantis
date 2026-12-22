"""Per-province reporting correction of the Ebola nowcast, learned from our own past nowcasts.

The province-trend nowcast ran low in Nord-Kivu in almost every round (newest week 0.84 of the
later count, against 0.93 in Ituri), so the neural forecasts started too low there. This learns,
for each province and each week age (lag 0 = newest nowcast week ... 4), the geometric mean of
past nowcast medians divided by the counts of the release the round is made from, using only
weeks at least two weeks old in that release (nearly final, nothing from later releases).
The correction factor is the inverse, clipped to [0.8, 1.5], and set to 1 for provinces or lags
without enough evidence. It scales the province's health-zone nowcast draws, so provinces and the
country stay sums of their zones.

    .venv/bin/python scripts/ebola_province_correction.py backtest
    .venv/bin/python scripts/ebola_province_correction.py table --release 2026-12-20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HUB = Path('production/hubs/BDBV-Modeling-Hub')
MIN_CASES = 20     # a week enters the learning only if the province has at least this many cases
MIN_ROUNDS = 2     # fewer past rounds at a lag: no correction
CLIP = (.8, 1.5)


def past_files():
    """Our past nowcasts made with the current (situation-report) method, by release date."""
    files = {Path(f).parts[3]: f for f in sorted(Path('data/ebola/replay').glob('*/sitrep/hub/model-output/*/*.csv'))}
    for ref, folder in [('2026-12-12', 'ensemble-2026-12-12-sitrep'), ('2026-12-19', 'ensemble-2026-12-19')]:
        release = str((pd.Timestamp(ref) - pd.Timedelta(days=6)).date())
        files[release] = f'data/ebola/{folder}/hub/model-output/ACCIDDA-Chromantis/{ref}-ACCIDDA-Chromantis.csv'
    return files


def medians(f):
    """Province nowcast medians [province, week] and the round's last data week."""
    d = pd.read_csv(f, dtype={'location': str})
    ref = Path(f).name[:10]
    last = pd.Timestamp(ref) - pd.Timedelta(days=7)
    d = d[(d.location.str.count('-') == 1) & (pd.to_datetime(d.target_end_date) <= last)]
    return d.groupby(['location', 'target_end_date']).value.median(), last


def table(release, series, files):
    """Correction factor [province, lag] for a round made from `release`, from earlier rounds only."""
    counts = series[series.as_of == release].set_index(['location', 'target_end_date']).observation
    newest = pd.Timestamp(series[series.as_of == release].target_end_date.max())
    rows = []
    for r, f in files.items():
        if r >= release:
            continue
        m, last = medians(f)
        for (loc, week), v in m.items():
            w = pd.Timestamp(week)
            if (newest - w).days // 7 < 2 or (loc, week) not in counts.index or counts[(loc, week)] < MIN_CASES:
                continue
            rows.append((loc, (last - w).days // 7, np.log(max(v, 1) / counts[(loc, week)])))
    if not rows:
        return pd.DataFrame(columns=['location', 'lag', 'rounds', 'ratio', 'factor'])
    t = pd.DataFrame(rows, columns=['location', 'lag', 'log_ratio']).groupby(['location', 'lag']).log_ratio.agg(['size', 'mean'])
    t = t.reset_index().rename(columns={'size': 'rounds'})
    t['ratio'] = np.exp(t['mean'])
    t['factor'] = np.where(t.rounds >= MIN_ROUNDS, np.clip(1 / t.ratio, *CLIP), 1.)
    return t.drop(columns='mean')


def apply(d, t):
    """Scale a hub-format file's province and zone samples by the factors; country = sum of zones."""
    d = d.copy()
    ref = pd.Timestamp(d.reference_date.iloc[0])
    last = ref - pd.Timedelta(days=7)
    week = pd.to_datetime(d.target_end_date)
    lag = ((last - week).dt.days // 7).clip(lower=0)      # forecast weeks take the newest week's factor
    prov = d.location.where(d.location.str.count('-') == 1, d.location.str.rsplit('-', n=1).str[0])
    f = pd.Series(t.set_index(['location', 'lag']).factor) if len(t) else pd.Series(dtype=float)
    factor = np.array([f.get((p, l), 1.) if l <= 4 else 1. for p, l in zip(prov, lag)])
    factor[(d.location == 'CD').to_numpy()] = 1.
    d['value'] = np.round(d.value * factor)
    zones = d[d.location.str.count('-') == 2]
    key = ['output_type_id', 'target_end_date']
    for level, keyfn in [('province', lambda s: s.str.rsplit('-', n=1).str[0]), ('CD', lambda s: 'CD')]:
        sums = zones.assign(p=keyfn(zones.location)).groupby(['p'] + key).value.sum()
        m = d.location.str.count('-') == 1 if level == 'province' else d.location == 'CD'
        idx = list(zip(d.location[m] if level == 'province' else ['CD'] * m.sum(), d.output_type_id[m], d.target_end_date[m]))
        d.loc[m, 'value'] = sums.reindex(idx).fillna(0).to_numpy()
    return d


def backtest():
    sys.path.insert(0, 'scripts')
    from score_ebola_hub import score_file, truth_at
    series = pd.read_csv(HUB / 'target-data/time-series.csv')
    scoring_release, truth, newest = truth_at()
    files = past_files()
    out = Path('data/ebola/province-correction-backtest')
    out.mkdir(exist_ok=True)
    rows, tables = [], []
    for release, f in files.items():
        t = table(release, series, files)
        tables.append(t.assign(release=release))
        d = pd.read_csv(f, dtype={'location': str})
        p = out / 'corrected' / Path(f).name
        p.parent.mkdir(exist_ok=True)
        apply(d, t).to_csv(p, index=False)
        rows += score_file(f, truth, newest, model='as submitted') + score_file(p, truth, newest, model='province-corrected')
    s = pd.DataFrame(rows)
    s = s[s.lag_in_release >= 2]
    s['level'] = s.location.map(lambda c: 'country' if c == 'CD' else ('province' if c.count('-') == 1 else 'health zone'))
    pd.concat(tables).to_csv(out / 'tables.csv', index=False)
    s.to_csv(out / f'scores-{scoring_release}.csv', index=False)
    print(f'scored on the {scoring_release} release, weeks at least two weeks old; mean WIS, lower is better')
    for name, g in [('all locations', s), ('Nord-Kivu', s[s.location == 'CD-NK']), ('Ituri', s[s.location == 'CD-IT'])]:
        print(f'--- {name}')
        print(g.pivot_table(index=['role', 'level'], columns='model', values='wis', aggfunc='mean').round(2).to_string())
        print(g.pivot_table(index=['role', 'level'], columns='model', values='in90', aggfunc='mean').round(2).add_prefix('cov90 ').to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['backtest', 'table'])
    parser.add_argument('--release')
    args = parser.parse_args()
    if args.command == 'backtest':
        backtest()
    else:
        series = pd.read_csv(HUB / 'target-data/time-series.csv')
        t = table(args.release, series, past_files())
        out = Path(f'data/ebola/province-correction-{args.release}.csv')
        t.to_csv(out, index=False)
        print(t.round(3).to_string(index=False))
        print(out)


if __name__ == '__main__':
    main()

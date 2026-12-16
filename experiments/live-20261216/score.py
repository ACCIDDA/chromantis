"""Paired 2026-27 WIS through the latest posted outcomes. Keep the US separate."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from chromantis.evaluation.quantiles import LEVELS
from chromantis.production.hubs import HUBS, truth

ROOT = Path('production/output/live-20261216')
SUB = Path('production/submissions')
KEYS = ['reference_date', 'target_end_date', 'location', 'target']
NEW = dict(flusight=['holidays', 'shifted', 'b7'], covid=['national'], rsv=['neighbors'])


def metrics(q, obs, model):
    d = q[LEVELS].join(obs.set_index(KEYS[1:]).observation, how='inner').dropna()
    if not d.index.is_unique:
        raise ValueError('Duplicate forecast tasks or truth')
    y = d.observation.to_numpy()[:, None]
    pred = d[LEVELS].to_numpy()
    assert (np.diff(pred, axis=1) >= -1e-9).all()
    wis = lambda diff: (2 * (LEVELS - (diff < 0)) * diff).mean(1)
    result = d[['observation']].assign(model=model, wis=wis(y-pred), logwis=wis(np.log1p(y)-np.log1p(pred)),
        c90=(d[.05] <= d.observation) & (d.observation <= d[.95]), bias=d[.5]-d.observation,
        q05=d[.05], q50=d[.5], q95=d[.95]).reset_index()
    result['h'] = (pd.to_datetime(result.target_end_date) - pd.to_datetime(result.reference_date)).dt.days // 7
    return result


def metro_paths():
    # October 24 used different folders and kept the first four-week version under the default name.
    for root in sorted(SUB.glob('2026-*/metrocast')):
        ref = root.parent.name
        if not '2026-10-24' <= ref <= '2026-12-12':
            continue
        stem = f'{ref}-ACCIDDA-Chromantis'
        if ref == '2026-10-24':
            yield root/(stem+'.parquet'), root/'full-season'/(stem+'-fullseason.parquet'), root/(stem+'-submitted.parquet')
        else:
            yield root/'winner'/(stem+'.parquet'), root/'fullseason'/(stem+'-fullseason.parquet'), root/(stem+'.parquet')


def metro():
    from metro import mixture
    obs = pd.read_csv('production/hubs/flu-metrocast/target-data/latest-data.csv')
    for path, full, filed in metro_paths():
        ref = filed.name[:10]
        def array(p):
            a = pd.read_parquet(p)
            for col in KEYS[:2]:
                a[col] = a[col].astype(str)
            h = (pd.to_datetime(a.target_end_date) - pd.Timestamp(ref)).dt.days // 7
            return a[h.between(-1, 3)].pivot(index=KEYS, columns='output_type_id', values='value')
        def score(a, name):
            assert a.notna().sum(axis=1).eq(100).all()
            return metrics(a.quantile(LEVELS, axis=1).T, obs, name)
        a = array(path)
        b = array(full).loc[a.index]
        sent = array(filed)
        for target, g in sent.groupby(level='target'):
            yield score(g.dropna(axis=1, how='all'), 'submitted')
        for n in (50,75):
            yield score(mixture(a,b,n), f'representative{n}')
        for n in [0, 25, 50, 75, 100]:
            ids = [f'S{i}' for i in range(1,101)]
            rng = np.random.default_rng(0)
            x = a[rng.choice(ids, n, replace=False)]
            z = b[rng.choice(ids, 100-n, replace=False)]
            yield score(pd.concat([x, z], axis=1, ignore_index=True), f'short{n}')


def states(hub):
    spec = HUBS[hub]
    obs = []
    for t in spec['targets']:
        d = truth(lambda f: (Path(spec['clone']) / f).read_bytes(), t)
        d['date'] = d.date.dt.strftime('%Y-%m-%d')
        print(t, 'latest', d.date.max())
        obs.append(d.assign(target=t).rename(columns={'date':'target_end_date', 'value':'observation'}))
    obs = pd.concat(obs)
    models = [hub, *NEW[hub], 'submitted']
    for name in NEW[hub]:
        if not any((ROOT/name/'2026-10-14').glob('*.csv')) and (ROOT/(name+'-preview')).exists():
            models.append(name+'-preview')
    for key in models:
        paths = (SUB.glob('2026-*/' + ('' if hub == 'flusight' else f'{hub}/') + '2026-*-ACCIDDA-Chromantis.csv')
                 if key == 'submitted' else (ROOT/key).glob('2026-*/2026-*-ACCIDDA-Chromantis.csv'))
        for p in sorted(paths):
            if not '2026-10-17' <= p.name[:10] <= '2026-12-12':
                continue
            a = pd.read_csv(p, dtype={'location':str, 'output_type_id':str}, low_memory=False)
            a = a[(a.output_type=='quantile') & a.target.isin(spec['targets'])].copy()
            a.output_type_id = a.output_type_id.astype(float)
            yield metrics(a.pivot(index=KEYS, columns='output_type_id', values='value'), obs, key)


def summarize(hub):
    df = pd.concat(metro() if hub == 'metro' else states(hub), ignore_index=True)
    df['area'] = 'local' if hub == 'metro' else np.where(df.location=='US','US','states')
    if hub != 'metro':
        df = df[df.location.isin(['US'] + [f'{i:02}' for i in range(1,57)])]
    root = ROOT / 'scores'
    root.mkdir(exist_ok=True, parents=True)
    df.to_csv(root / f'{hub}-tasks.csv', index=False)
    rows = []
    for (target, area), d in df.groupby(['target','area']):
        base = 'short50' if hub == 'metro' else hub
        if base not in set(d.model):
            print(target, 'only', sorted(d.model.unique()))
            continue
        b = d[d.model == base]
        for name, v in d.groupby('model'):
            g = v.merge(b, on=KEYS, suffixes=('', '_base'), validate='1:1')
            if g.empty:
                continue
            delta = lambda a,c: 100*(a/c-1) if c else np.nan
            by = g.groupby('reference_date')[['wis','wis_base']].sum()
            loo = by.sum()-by
            changes = 100*(loo.wis/loo.wis_base-1)
            mature = g[g.target_end_date < g.target_end_date.max()]
            rows.append(dict(target=target, area=area, model=name, n=len(g), weeks=len(by),
                wis=g.wis.mean(), baseline=g.wis_base.mean(), change=delta(g.wis.mean(),g.wis_base.mean()),
                logwis=g.logwis.mean(), logchange=delta(g.logwis.mean(),g.logwis_base.mean()),
                c90=g.c90.mean(), bias=g.bias.mean(), won=int((by.wis < by.wis_base).sum()),
                worst_loo=changes.max(), excl_last=delta(mature.wis.mean(),mature.wis_base.mean())))
    table = pd.DataFrame(rows)
    table.to_csv(root / f'{hub}-summary.csv', index=False)
    if len(table):
        print(table[table.area!='US'].round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('hub', choices=[*NEW, 'metro'])
    summarize(parser.parse_args().hub)

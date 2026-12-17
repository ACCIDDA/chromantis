"""Full-season matched comparisons of the December 16 recipes using saved held-out fits."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fall import LEVELS, OUT, ROOT, WEIGHTS, loss, scale, scores
from chromantis.evaluation.ensembles import combine
from chromantis.problem import Problem

PAIRS = dict(flu=('b7', 'holidays', 'flusight'), covid=('covid', 'national'), rsv=('rsv', 'neighbors'))
PROBLEM = Problem.load('problems/us-respiratory-joint-short-term-coverage.json')
CACHE = Path('data/experiments/rp16-baselines')
POP = pd.read_csv('data/metadata/locations.csv').set_index('abbreviation').population


def sources(model, season):
    # Exactly the eight seeds per recipe used for the fall comparison.
    spec = json.loads((ROOT/model/'release.json').read_text())
    view = {.5: 'half', 1: 'corrected'}[spec.get('correction_strength', 1.)]
    with np.load(ROOT/'heldout'/f'{model}.npz') as saved:
        assert len(saved['sources']) == 8 * len(spec['recipes'])
        return [Path(p)/f'eval_{season}'/view/'forecasts.npz' for p in saved['sources']]


def read_model(paths, refs, locs, targets, *, return_members=False, weeks=4):
    members = []
    for path in paths:
        with np.load(path) as f:
            dates = f['target_dates'].astype('datetime64[D]')
            ix = np.searchsorted(dates[:,0], refs)
            np.testing.assert_array_equal(dates[ix], refs[:,None]+7*np.arange(weeks))
            np.testing.assert_array_equal(f['locations'], locs)
            np.testing.assert_array_equal(f['quantile_levels'], LEVELS)
            cs = [list(f['target_names']).index(t) for t in targets]
            members.append(np.take(f['quantiles'][:,ix], cs, axis=3))
    values = np.stack(members)
    q = mixture(values, targets)
    return (q, values) if return_members else q


def mixture(values, targets):
    assert np.isfinite(values).all()
    # Each chunk is one issue, all targets and locations. Preserve equal seed and recipe weight.
    q = np.empty(values.shape[1:], dtype=float)
    for i in range(values.shape[2]):
        for c in range(2):
            q[:,i,:,c] = combine([dict(values=values[:,:,i], channels=[0,1])], c, 'mixture')
    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    if 'nhsn_flu_admissions' in targets:
        q[:,:,:,1] = np.minimum(q[:,:,:,1], .25)
    return q


def collect(disease, season):
    models = PAIRS[disease]
    target = [f'nhsn_{disease}_admissions', f'nssp_{disease}_proportion']
    paths = {k:sources(k, season) for k in models}
    shared = None
    for files in paths.values():
        for path in files:
            with np.load(path) as f:
                ref = set(f['target_dates'][:,0].astype('datetime64[D]'))
                shared = ref if shared is None else shared & ref
    refs = np.array(sorted(shared))
    assert len(refs) >= 50
    dates = refs[:,None]+7*np.arange(4)
    # Hold the evaluation labels and report-availability groups fixed across all models.
    # Use the challenger's original masks before applying trees or filling missing reports.
    with np.load(paths[models[1]][0].parents[1]/'forecasts.npz') as f:
        locs = f['locations']
        ix = np.searchsorted(f['target_dates'][:,0].astype('datetime64[D]'), refs)
        np.testing.assert_array_equal(f['target_dates'][ix].astype('datetime64[D]'), dates)
        cs = [list(f['target_names']).index(t) for t in target]
        y = np.take(f['truth'][ix], cs, axis=2)
        mask = np.take(f['mask'][ix], cs, axis=2).astype(bool)
        mask &= (PROBLEM.fold_labels(dates.ravel()).reshape(dates.shape) == season)[:,:,None,None]
        hub = 'flusight' if disease == 'flu' else disease
        visible = f[f'available_{hub}'][ix] & ~f[f'filled_{hub}'][ix]
        ch = [list(f['input_names']).index(t) for t in target]
        visible = np.take(visible, ch, axis=2)
        age = np.where(visible.any(1), visible[:,::-1].argmax(1), -1)
    assert set(locs) == set(POP.loc[locs].index) and len(locs) == 52
    q = {}
    for model, files in paths.items():
        print(season, model, len(files), flush=True)
        q[model] = read_model(files, refs, locs, target)
        # Verify that the independently reconstructed mixtures reproduce the original fall window.
        with np.load(ROOT/'heldout'/f'{model}.npz') as old:
            keep = np.char.startswith(old['dates'][:,0].astype(str), season[:4]+'-')
            ix = np.searchsorted(refs, old['dates'][keep,0].astype('datetime64[D]'))
            np.testing.assert_array_equal(locs,old['locs'])
            np.testing.assert_allclose(q[model][:,ix], old['q'][:,keep], atol=1e-9)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE/f'{disease}-{season}.npz', dates=dates, locations=locs, truth=y, mask=mask,
                        age=age, targets=target, **q)


def phase(end,locations,y):
    # Retrospective phase uses the local peak among scorable weeks and centered
    # two-week movement. Neither is available to the forecaster.
    obs = pd.DataFrame(dict(day=end, loc=locations, y=y)).drop_duplicates()
    table = obs.pivot(index='day', columns='loc', values='y').sort_index()
    table = table.reindex(pd.date_range(table.index.min(), table.index.max(), freq='7D'))
    peak = table.idxmax().loc[locations].to_numpy().astype('datetime64[D]')
    near = abs((end-peak).astype(int)) <= 14
    change = (table.shift(-1)-table.shift(1)).to_numpy()[table.index.get_indexer(end),
                                                          table.columns.get_indexer(locations)]
    return dict(peak=near,rise=(change>0)&~near,decline=(change<0)&~near)


def summarize(disease, season, cache=CACHE):
    parent, new, *others = PAIRS[disease]
    rows, weeks = [], []
    with np.load(cache/f'{disease}-{season}.npz') as f:
        locs, dates = f['locations'], f['dates']
        for c, signal in enumerate(f['targets']):
            count = c == 0
            valid = f['mask'][:,:,c]
            i,h,l = np.nonzero(valid)
            y = f['truth'][:,:,c][valid].astype(float)
            ref, end = dates[i,0], dates[i,h]
            age = f['age'][i,c,l]
            pop = POP.loc[locs].to_numpy()[l]
            state = locs[l] != 'US'
            groups = dict(states=state, US=~state, fresh=age==0, stale=age>0, absent=age<0,
                          large=pop>=10_000_000, smaller=pop<10_000_000,
                          **phase(end,locs[l],y),
                          summer=np.isin(pd.DatetimeIndex(end).month, [6,7,8]), later=h>=2)
            groups.update({f'h{j}': h==j for j in range(4)})
            if disease == 'rsv' and season == '2024-2025':
                groups['startup'] = ref < np.datetime64('2024-11-09')
                groups['after-startup'] = ref >= np.datetime64('2024-11-09')
            preds = {k:f[k][:,:,:,c][:,valid].T for k in PAIRS[disease]}
            half = scale((preds[parent]+preds[new])/2, 1., count)
            baseline = loss(half,y)*(1 if count else 100)
            for a in WEIGHTS:
                for b in WEIGHTS:
                    w = np.where(h<2,a,b)[:,None]
                    preds[f'w{a:g}-{b:g}'] = scale((1-w)*preds[parent]+w*preds[new], 1., count)
            for name,q in preds.items():
                result = scores(q,y,count)
                common = dict(season=season,target=signal,model=name)
                for k,m in groups.items():
                    use = m if k=='US' else m & state
                    if use.any():
                        rows.append(dict(**common, group=k,n=use.sum(),**result[use].mean().to_dict()))
                by = pd.DataFrame(dict(ref=ref,wis=result.wis,half=baseline,n=1))[state].groupby('ref').sum()
                left = by.sum()-by
                for day,r in by.iterrows():
                    weeks.append(dict(**common,reference=day.date(),n=int(r.n),wis=r.wis/r.n,
                                      omitted_change_pct=100*(left.loc[day,'wis']/left.loc[day,'half']-1)))
    return rows, weeks


if __name__ == '__main__':
    cases = [(d,s) for d in PAIRS for s in PROBLEM.folds]
    action = sys.argv[1]
    if action == 'collect':
        collect(*cases[int(sys.argv[2])])
    elif action == 'rank':
        rows, weeks = [], []
        for case in cases:
            r,w = summarize(*case)
            rows.extend(r)
            weeks.extend(w)
        df = pd.DataFrame(rows)
        df.to_csv(OUT/'season-scores.csv',index=False)
        pd.DataFrame(weeks).to_csv(OUT/'season-issues.csv',index=False)
        print(df[(df.group=='states') & df.model.isin(['w0-0','w0-0.5','w0.5-0.5','w1-1'])].pivot(
            index=['target','season'],columns='model',values='wis').round(5).to_string())
    else:
        for j,(d,s) in enumerate(cases):
            if action == 'plan':
                for k in PAIRS[d]:
                    files = sources(k,s)
                    assert all(p.is_file() for p in files)
                    print(j,d,s,k,len(files))
            elif action == 'status':
                print(j,d,s,'cached' if (CACHE/f'{d}-{s}.npz').exists() else 'pending')
            else:
                raise ValueError(action)

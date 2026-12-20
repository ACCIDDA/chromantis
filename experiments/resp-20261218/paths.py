"""Compare intact samples with the same members matched to fixed weekly quantiles."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset import cv
from chromantis.dataset.build import load
from chromantis.evaluation.quantiles import LEVELS
from chromantis.experiment.planner import read_jobs, seed_state
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

ROOT = Path('data/experiments')
OLD = dict(flu='RATE.weekly.ed.relative', rsv='RATE.half.original.baseline',
           covid='growth.RATE.paths.changes.none.baseline')
SEASONS = ['2025-2026', '2024-2025']


def fixed(disease, season):
    folder = ROOT/'rp16-strict'
    if disease == 'rsv':
        folder /= 'rv-s-r01'
    with np.load(folder/'reported'/f'{disease}-{season}.npz') as z:
        f = dict(z)
    if disease == 'flu':
        q = (f['b7'] + f['holidays']) / 2
        q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    else:
        # Retain neural admission quantiles, add trees only to ED.
        folder = ROOT/'rp16-resp-trees-confirm'/f'{disease}-{season}'
        with np.load(folder/'reported-weekly.npz') as z:
            np.testing.assert_array_equal(z['parent'], f[disease])
            q = z['parent'].copy()
            q[:,:,:,1] = (q[:,:,:,1]+z['change-7'][:,:,:,1])/2
    return f, q


def rise(problem, scenario, season, f):
    # Common phase definition at issue time, before any model-specific correction.
    eps = cv.score_episodes(load(problem.panel), problem, scenario, season)
    by_end = {str(e['context_dates'][-1]): e for e in eps}
    x = []
    for day in f['dates'][:,0]:
        e = by_end[str(day - np.timedelta64(7,'D'))]
        np.testing.assert_array_equal(e['locations'], f['locations'])
        np.testing.assert_array_equal(e['input_names'], f['targets'])
        x.append(np.where(e['available'][-4:], e['values'][-4:], np.nan))
    x = np.stack(x)
    a, b = x[:,:2].mean(1), x[:,2:].mean(1)
    return b-a >= np.maximum(.1*a, np.array([5.,.0005])[:,None])


def draws(root, job, season, f):
    pieces = []
    for seed in job['seeds']:
        attempt, _, done = seed_state(root, job['scenario'], seed)
        if not done:
            raise ValueError(f"Missing {job['name']} seed {seed}")
        with np.load(attempt/f'eval_{season}/corrected/forecasts.npz') as z:
            dates = z['target_dates'].astype('datetime64[D]')
            ix = np.searchsorted(dates[:,0], f['dates'][:,0])
            np.testing.assert_array_equal(dates[ix], f['dates'])
            np.testing.assert_array_equal(z['locations'], f['locations'])
            np.testing.assert_array_equal(z['target_names'], f['targets'])
            use = f['mask']
            assert z['mask'][ix][use].all()
            np.testing.assert_allclose(z['truth'][ix][use], f['truth'][use])
            pieces.append(z['samples'][ix])
    x = np.concatenate(pieces, axis=1)
    assert x.shape == (len(ix),512*len(job['seeds']),4,2,52) and np.isfinite(x).all()
    return x


def match(order, q):
    # Pin both order statistics around each issued quantile and interpolate between them.
    n = len(order)
    knots = LEVELS*(n-1)
    a, b = np.floor(knots).astype(int), np.ceil(knots).astype(int)
    assert (a[1:]>b[:-1]).all() and np.all(np.diff(q, axis=0)>=0)
    values = np.empty_like(order, dtype=float)
    values[:a[0]], values[b[-1]+1:] = q[0], q[-1]
    for k, (lo, hi) in enumerate(zip(a,b)):
        values[lo:hi+1] = q[k]
        if k:
            start = b[k-1]
            w = np.arange(1,lo-start)[:,None,None,None]/(lo-start)
            values[start+1:lo] = q[k-1]+w*(q[k]-q[k-1])
    values[:,:,0] = np.floor(values[:,:,0]+.5)
    y = np.empty_like(values)
    np.put_along_axis(y, order, values, axis=0)
    np.testing.assert_allclose(np.quantile(y, LEVELS, axis=0), q, rtol=0, atol=1e-10)
    return y


def wis(q, y):
    error = y - q
    return (2*(LEVELS[:,None]-(error<0))*error).mean(0)


def adjustments(x, benchmark, disease, group):
    order = x.argsort(axis=0, kind='stable')
    matched = match(order, benchmark)
    x[:,:,0] = np.floor(x[:,:,0].clip(min=0)+.5)
    x[:,:,1] = x[:,:,1].clip(0, .25 if disease=='flu' else 1.)
    yield 'native', x
    yield 'matched', matched
    if group in ('geography', 'architecture', 'reports'):
        # Fixed choices before the geography round. Week 0 often favored the
        # benchmark, while matching all four weeks sometimes hurt reversals.
        q = np.quantile(x, LEVELS, axis=0)
        q[:,:,0] = np.floor(q[:,:,0]+.5)
        q = (q+benchmark)/2
        q[:,:,0] = np.floor(q[:,:,0]+.5)
        half = match(order, q)
        yield 'half', half
        # Benchmark weights 100%, 50%, 0%, 0%. Keep the late draws intact.
        yield 'early', np.concatenate([matched[:,:1], half[:,1:2], x[:,2:]], axis=1)
    if group in ('architecture', 'reports'):
        # The early adjustment consistently hurt flu reversal probabilities.
        # Carry each member's week 0 adjustment through all four weeks to
        # preserve absolute changes except where a physical bound intervenes.
        anchors = [('shift', matched)]
        if group == 'reports':
            # Full shifts helped raw flu admission WIS but lost ground on
            # log WIS. Apply the same procedure with 50/50 week 0 quantiles.
            anchors.append(('half_shift', half))
        for label, anchor in anchors:
            shifted = x + (anchor[:,:1] - x[:,:1])
            shifted[:,:,0] = shifted[:,:,0].clip(min=0)
            shifted[:,:,1] = shifted[:,:,1].clip(0, .25 if disease=='flu' else 1.)
            shifted[:,0] = anchor[:,0]
            yield label, shifted


def scores(x, f, i, rising, model):
    for c, target in enumerate(f['targets']):
        scale = 100 if c else 1
        observed = f['truth'][i,:,c].T
        mask = f['mask'][i,:,c].T
        samples = x[:,:,c].transpose(0,2,1)
        loc, h = np.nonzero(mask)
        q = np.quantile(samples[:,loc,h], LEVELS, axis=0)
        if c == 0:
            q = np.floor(q+.5)
        y = observed[loc,h]
        info = dict(model=model, target=target, issue=f['dates'][i,0])
        weekly = pd.DataFrame(dict(**info, location=f['locations'][loc], horizon=h,
            wis=scale*wis(q,y), bias=scale*(q[11]-y), rise=rising[i,c,loc],
            cover50=(q[6]<=y)&(q[-7]>=y), cover90=(q[2]<=y)&(q[-3]>=y),
            width90=scale*(q[-3]-q[2])))
        if not c:
            weekly['logwis'] = wis(np.log1p(q), np.log1p(y))
        yield 'weekly', weekly
        valid = mask.all(1)
        if not valid.any():
            continue
        a, b = samples[:,valid], observed[valid]
        # Earliest maximum breaks ties. Reversal = a meaningful decline between forecast fortnights.
        def decline(p):
            first = p[...,:2].mean(-1)
            return first-p[...,2:].mean(-1) >= np.maximum(.1*first, .0005 if c else 5.)
        pred, actual = a.argmax(2), b.argmax(1)
        rps = sum(((pred<=k).mean(0)-(actual<=k))**2 for k in range(3))
        prob = decline(a).mean(0)
        yield 'paths', pd.DataFrame(dict(**info, location=f['locations'][valid], rise=rising[i,c,valid],
            peak_week_rps=rps, peak_wis=scale*wis(np.quantile(a.max(2), LEVELS, axis=0), b.max(1)),
            decline_probability=prob, decline_observed=decline(b), decline_brier=(prob-decline(b))**2))


def evaluate(name, index):
    root = ROOT/name
    disease = name.split('-')[1]
    season = SEASONS[index%2]
    jobs = read_jobs(root)
    if name.startswith('rp16-'):
        label = OLD[disease].replace('RATE', ['base','slow'][index//2])
        job, = [j for j in jobs if j['name']==label]
    else:
        job = jobs[index//2]
    if name == 'rp18-covid-reports':
        # Use the same prespecified subset even if faster recipes finish more seeds.
        assert job['seeds'][:3] == [760, 761, 762]
        job = dict(job, seeds=job['seeds'][:3])
    print(name, job['name'], season, flush=True)
    f, benchmark = fixed(disease, season)
    problem = Problem.load(root/'problem.json')
    rising = rise(problem, Scenario.from_string(job['scenario']), season, f)
    bank = draws(root, job, season, f)
    dest = ROOT/'rp18-projections'/name/job['name']/season
    dest.mkdir(exist_ok=True, parents=True)
    rows = dict(weekly=[], paths=[])
    keep = np.random.default_rng(1812).choice(bank.shape[1],128,replace=False)
    group = name.split('-')[-1]
    examples = {}
    for i, x in enumerate(bank):
        for label, data in adjustments(x, benchmark[:,i], disease, group):
            examples.setdefault(label, []).append(data[keep])
            for kind, frame in scores(data, f, i, rising, label):
                rows[kind].append(frame)
    np.savez_compressed(dest/'examples.npz', **examples, member=keep, seeds=job['seeds'], rise=rising,
                        **{k:f[k] for k in ('dates','locations','targets','mask','truth')})
    for kind, blocks in rows.items():
        table = pd.concat(blocks, ignore_index=True)
        assert len(table)==len(examples)*(f['mask'].sum() if kind=='weekly' else f['mask'].all(1).sum())
        table.to_csv(dest/f'{kind}.csv.gz',index=False)
        print(table[table.location!='US'].groupby(['target','model']).mean(numeric_only=True).to_string())


if __name__ == '__main__':
    evaluate(sys.argv[1], int(sys.argv[2]))

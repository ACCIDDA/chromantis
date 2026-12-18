"""Check COVID growth feedback on 4,096 draws at two learning rates.

The 128-path screen suggested using ED's own growth surprise for ED
and pooling the two signals for admissions. Discard the newest week,
apply half the log surprise to horizons 2 and 3, leave 0 and 1 alone.
Freeze those choices before the second batch of path templates and
before inspecting the chronological GRUs. The weekly tree and blend
distributions stay fixed across templates. Only the chronological GRUs
on their own constitute a forward training check.
"""
from itertools import product
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from chromantis.dataset.build import for_hub, load
from chromantis.experiment.planner import read_jobs
from direct import inputs
from extended import twelve
from fall import LEVELS, OUT, scores
from fall_inputs import SEASON
from growth_feedback import ROOT, reports, residuals
from issue_uncertainty import compare
from shortlist import PROBLEM
from strict import archived_rises, reference
from trajectory import direction, draw_bank, files, metrics, round_draws

DEST = ROOT.with_name('rp16-covid-feedback')
CASES = list(product(['amplitude','pulse','forward'],PROBLEM.folds,['base','slow']))
CASES += [('refit',SEASON,r) for r in ('base','slow')]
KEYS = ['source','forecast','season','target','group']


def reservoirs(source,s,rate):
    if source in ('amplitude','refit'):
        f,x,seeds,tree,blend = inputs('covid',s,'archived',rate)
        assert seeds[0]==(576 if source=='refit' else 536)
    else:
        with np.load(reference('covid',s)) as a:
            f = dict(a)
        f['past'] = archived_rises('covid',s,f)
        forward = source=='forward'
        root = ROOT.with_name('rp16-covid-'+source)
        name = f'growth.{rate}.paths.changes.admissions'+('-0' if forward else '.baseline')
        job, = [j for j in read_jobs(root) if j['name']==name]
        seeds = job['seeds']
        assert seeds[0]==(616 if forward else 600)
        x = draw_bank(files(job,s,'archived',root),twelve(f) if forward else f,'archived',continuous=True)
        if forward:
            # Four weeks only, never project a step at the week four boundary into the longer forecast.
            return f,seeds,x[:,:,:4].copy(),{}
        from shortlist import candidates, FRESH
        _,m = candidates('covid',s,'archived',FRESH['covid'])
        tree,blend = m['scaled_trees'],m['scaled_quarter']
    return f,seeds,x,dict(blend=blend,tree=tree)


def variants(x,f,y):
    z = residuals(f['dates'],f['age'],x,y,1)
    joint = np.nansum(z,axis=1,keepdims=True)/np.isfinite(z).sum(1,keepdims=True).clip(min=1)
    own = np.nan_to_num(z)
    signal = np.concatenate([joint,own[:,1:]],axis=1)
    yield 'unchanged',x
    for label,r in [('half',.5*signal),('quarter',.25*signal),('full',signal),
                    ('ed_both',.5*own[:,1:]),('inverse',-.5*signal)]:
        change = np.where(np.isin(f['age'],[0,1]),r,0.)
        a = x.copy()
        a[:,:,2:] *= np.exp(change)[:,None,None]
        a[:,:,2:,0] = np.floor(a[:,:,2:,0]+.5)
        a[:,:,2:,1] = a[:,:,2:,1].clip(max=1.)
        np.testing.assert_array_equal(a[:,:,:2],x[:,:,:2])
        yield label,a


def collect(dest,source,s,rate):
    dest.mkdir(exist_ok=True,parents=True)
    f,seeds,x,quantiles = reservoirs(source,s,rate)
    assert x.shape==(len(f['dates']),4096,4,2,52)
    panel = for_hub(load('data/processed/panel-coverage.npz'),'covid')
    y = reports('covid',s,panel,f)
    member = np.random.default_rng(1612).choice(4096,128,replace=False)
    rows = []
    for name,q in [('network',None),*quantiles.items()]:
        if q is None:
            samples = round_draws(x.copy(),'covid').astype(float)
        else:
            samples = np.stack([match_quantiles(z.argsort(axis=0,kind='stable'),q[:,i]) for i,z in enumerate(x)])
        saved = {}
        for label,a in variants(samples,f,y):
            if label in ('unchanged','half'):
                saved[label] = a[:,member]
            for c,t in enumerate(f['targets']):
                info = dict(target=t,forecast=name,model=label)
                valid = f['mask'][:,:,c] & (f['locations']!='US')
                rise = np.isfinite(f['past'][:,c])
                for k in (0,1):
                    i,h,l = np.nonzero(valid[:,2*k:2*k+2])
                    h += 2*k
                    pred = np.quantile(a[i,:,h,c,l],LEVELS,axis=1).T
                    if c==0:
                        pred = np.floor(pred+.5)
                    if label=='unchanged' and q is not None:
                        np.testing.assert_array_equal(pred,q[:,i,h,c,l].T)
                    sc = scores(pred,f['truth'][i,h,c,l],c==0)
                    row = sc.assign(ref=f['dates'][i,0],**info)
                    rows.append(row.assign(group='later' if k else 'early'))
                    if k:
                        rows.append(row[rise[i,l]].assign(group='rising_later'))
                i,l = np.nonzero(valid.all(1))
                pred,obs = a[i,:,:,c,l],f['truth'][i,:,c,l]
                path = metrics(pred,obs,c==0).assign(ref=f['dates'][i,0],**info)
                rows.append(path.assign(group='paths'))
                keep = rise[i,l]
                change = direction(pred[keep],obs[keep],f['past'][i[keep],c,l[keep]],c==0)
                rows.append(path[keep].assign(**change,group='rising_paths'))
            del a
        np.savez_compressed(dest/f'{name}.npz',seeds=seeds,member=member,**saved,
                            **{k:f[k] for k in ['locations','targets','mask','dates','age','past','truth']})
        del samples
    data = pd.concat(rows)
    by = data.groupby(['target','forecast','group','ref','model'])
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(dest/'issues.tmp.csv')
    (dest/'issues.tmp.csv').replace(dest/'issues.csv')


def rank():
    a = pd.concat(pd.read_csv(DEST/'-'.join(case)/'issues.csv',parse_dates=['ref']).assign(
        source=case[0],season=case[1],rate=case[2]) for case in CASES)
    summaries,tests = [],[]
    for key,g in a.groupby(KEYS):
        labels = dict(zip(KEYS,key))
        paths = key[-1].endswith('paths')
        metrics_ = ['peak_week_rps','peak_wis','large_brier','reversal_brier','change_wis','direction_rps'] if paths else [
            'wis','logwis','bias','c50','c90']
        values = [k for k in metrics_ if g[k].notna().all()]
        for rate,d in [('mean',g),*g.groupby('rate')]:
            by = d.groupby(['ref','model'])
            assert by.size().eq(2 if rate=='mean' else 1).all() and d.groupby('ref').n.nunique().eq(1).all()
            z = by[['n',*values]].mean().reset_index()
            if key[-1]=='early':
                assert z.groupby('ref').wis.nunique().eq(1).all()
            counts = z.groupby('model').n.sum()
            total = z[values].mul(z.n,axis=0).groupby(z.model).sum()
            summaries.append(total.div(counts,axis=0).assign(n=counts,issues=z.ref.nunique(),**labels,rate=rate))
            if rate!='mean' or z.ref.nunique()<5 or key[-1]=='early':
                continue
            dates = pd.date_range(z.ref.min(),z.ref.max(),freq='7D')
            full = pd.MultiIndex.from_product([dates,z.model.unique()],names=['ref','model'])
            frame = z.set_index(['ref','model']).reindex(full,fill_value=0).reset_index()
            pairs = [(m,'unchanged') for m in z.model.unique() if m!='unchanged']
            for k in values:
                if k not in ('c50','c90','bias'):
                    tests.extend(compare(frame,pairs,k,**labels,active_issues=z.ref.nunique()))
    pd.concat(summaries).to_csv(OUT/'covid-feedback.csv')
    pd.DataFrame(tests).to_csv(OUT/'covid-feedback-comparisons.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='rank':
        rank()
    elif sys.argv[1]=='collect':
        case = CASES[int(sys.argv[2])]
        dest = DEST/'-'.join(case)
        if not (dest/'issues.csv').exists():
            collect(dest,*case)
    else:
        todo = [i for i,c in enumerate(CASES) if not (DEST/'-'.join(c)/'issues.csv').exists()]
        if len(sys.argv)>2:
            sources = ['amplitude','refit'] if sys.argv[2]=='ready' else [sys.argv[2]]
            todo = [i for i in todo if CASES[i][0] in sources]
        print(len(CASES),'COVID growth feedback ensembles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

"""Keep current flu admission levels and use more of each raw MLP path after a visible rise.

The four most recent consecutive reports must rise by at least five admissions
and 10% from the first pair to the second. Allow a one-week delay. Only on
those issues and locations, move weeks 2 and 3 halfway from the disease blend
toward the same member's neural levels. Contrast starting one week earlier,
moving by the growth ratio or change in counts, and 25% or 100% weight.
The 128 saved members at learning rate 0.0005 suggested these comparisons.
Keep the weekly blend fixed while replacing the path source with eight
other fits of the same model, and repeat at both rates. No new outcomes.
"""
from itertools import product
import sys

import numpy as np
import pandas as pd

from blend_paths import match_quantiles
from direct import inputs
from fall import LEVELS, OUT, scores
from fall_inputs import SEASON
from issue_uncertainty import compare
from shortlist import PROBLEM, ROOT
from trajectory import direction, metrics

DEST = ROOT/'rp16-flu-rises'
RATES = ('base','slow')
CASES = list(product(('gap-confirm','release'),PROBLEM.folds,('archived','reported'),RATES))
CASES.extend(('refit',SEASON,'archived',r) for r in RATES)
PRIMARY = 'half_levels'


def alternatives(x,q,past):
    # Set the weekly distribution using full continuous ranks before rounding.
    b = match_quantiles(x.argsort(axis=0,kind='stable'),q)[:,:,0]
    raw = np.floor(x[:,:,0].astype(float)+.5)
    rise = np.isfinite(past)[None,None,:]
    yield 'blend',b
    start = raw[:,:2].mean(1,keepdims=True)
    anchor = b[:,:2].mean(1,keepdims=True)
    for name,h,k in [('quarter_levels',2,.25),(PRIMARY,2,.5),('full_levels',2,1.),
                     ('earlier',1,.5),('ratio',2,.5),('change',2,.5)]:
        later = raw[:,h:]
        if name=='ratio':
            later = (later+5)*(anchor+5)/(start+5)-5
        if name=='change':
            later = later+anchor-start
        out = b.copy()
        out[:,h:] = np.where(rise,np.floor(np.maximum(0,(1-k)*b[:,h:]+k*later)+.5),b[:,h:])
        np.testing.assert_array_equal(out[:,:h],b[:,:h])
        yield name,out


def collect(dest,source,s,v,rate):
    dest.mkdir(exist_ok=True,parents=True)
    f,x,seeds,_,prior = inputs('flu',s,v,rate,source=None if source=='refit' else source)
    assert seeds[0]=={'release':568,'gap-confirm':520,'refit':584}[source]
    assert f['targets'][0]=='nhsn_flu_admissions' and f['locations'][-1]=='US'
    rows,paths,examples = [],[],{}
    member = np.random.default_rng(1612).choice(4096,128,replace=False)
    for i,ref in enumerate(f['dates'][:,0]):
        past = f['past'][i,0]
        mask = f['mask'][i,:,0]
        y = f['truth'][i,:,0]
        h,l = np.nonzero(mask)
        state,rise = l!=51,np.isfinite(past[l])
        complete = mask.all(0)&np.isfinite(past)&(f['locations']!='US')
        for model,z in alternatives(x[i],prior[:,i],past):
            info = dict(model=model,ref=ref)
            q = np.floor(np.quantile(z,LEVELS,axis=0)+.5)
            check = np.ones(y.shape,bool)
            if model!='blend':
                check[1 if model=='earlier' else 2:] = ~np.isfinite(past)
            np.testing.assert_array_equal(q[:,check],prior[:,i,:,0][:,check])
            loss = scores(q[:,h,l].T,y[h,l],True)
            for group,take in [('all',state),('US',~state),('h0',state&(h==0)),('later',state&(h>=2)),
                               ('rising',state&rise),('rising_later',state&rise&(h>=2)),
                               ('current_rising_later',state&rise&(h>=2)&(f['age'][i,0,l]==0))]:
                if take.any():
                    rows.append(dict(**info,group=group,n=take.sum(),**loss[take].mean().to_dict()))
            if complete.any():
                draws = z.transpose(2,0,1)[complete]
                truth = y.T[complete]
                a = metrics(draws,truth,True)
                a = a.assign(**direction(draws,truth,past[complete],True))
                paths.append(dict(**info,group='rising_paths',n=len(a),**a.mean().to_dict()))
            if v=='archived' and model in ('blend',PRIMARY,'ratio'):
                examples.setdefault(model,[]).append(z[member])
    if examples:
        np.savez_compressed(dest/'examples.npz',member=member,seeds=seeds,locations=f['locations'],
            dates=f['dates'],past=f['past'][:,0],truth=f['truth'][:,:,0],mask=f['mask'][:,:,0],
            **{k:np.stack(a) for k,a in examples.items()})
    pd.DataFrame(paths).to_csv(dest/'paths.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'issues.tmp.csv',index=False)
    (dest/'issues.tmp.csv').replace(dest/'issues.csv')


def rank():
    changes = []
    for kind in ('issues','paths'):
        a = pd.concat(pd.read_csv(DEST/'-'.join(c)/f'{kind}.csv',parse_dates=['ref']).assign(
            source=c[0],season=c[1],inputs=c[2],rate=c[3]) for c in CASES)
        keys = ['source','season','inputs','group']
        values = ['wis','logwis','bias','c50','c90','width90'] if kind=='issues' else [
            'peak_week_rps','peak_wis','reversal_brier','large_brier','direction_rps','change_wis']
        by = a.groupby(keys+['rate','model'])
        scores_ = a[values].mul(a.n,axis=0).groupby([a[k] for k in keys+['rate','model']]).sum()
        scores_.div(by.n.sum(),axis=0).assign(n=by.n.sum()).to_csv(OUT/f'flu-rise-transfer-{kind}.csv')
        for key,g in a.groupby(keys):
            groups = g.groupby(['ref','model'])
            assert groups.size().eq(2).all() and g.groupby('ref').n.nunique().eq(1).all()
            if g.ref.nunique()<5:
                continue
            d = groups[['n',*values]].mean()
            assert len(d)==g.ref.nunique()*g.model.nunique()
            ix = pd.MultiIndex.from_product([pd.date_range(g.ref.min(),g.ref.max(),freq='7D'),
                                             g.model.unique()],names=['ref','model'])
            z = d.reindex(ix,fill_value=0).reset_index()
            pairs = [(k,'blend') for k in g.model.unique() if k!='blend']
            for metric in (values[:2] if kind=='issues' else values):
                changes.extend(compare(z,pairs,metric,active_issues=g.ref.nunique(),**dict(zip(keys,key))))
    result = pd.DataFrame(changes)
    result.to_csv(OUT/'flu-rise-transfer-comparisons.csv',index=False)
    print(result.query("inputs=='archived' and model==@PRIMARY and group in ['rising_paths','rising_later']")
          .pivot(index=['source','season'],columns='metric',values='change_pct').round(2).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        case = CASES[int(sys.argv[2])]
        dest = DEST/'-'.join(case)
        if not (dest/'issues.csv').exists():
            collect(dest,*case)
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,c in enumerate(CASES) if not (DEST/'-'.join(c)/'issues.csv').exists()]
        print(len(CASES),'archived or revised-fill ensembles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

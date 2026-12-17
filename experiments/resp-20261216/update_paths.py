"""What can last Wednesday's flu paths tell us after the first week reports arrive?

Use the 128 saved joint draws. Compare only the three dates still in the future.
The update is a deterministic ensemble square-root filter applied separately per
location. Standard deviations on the log scale are sensitivity settings, not
estimates of the reporting process. Both the fresh and older forecasts use the
same fitted networks. No realized labels are used in updating the trajectories.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from fall import LEVELS, OUT, loss, scores
from issue_uncertainty import compare
from trajectory import reversals
from trees import PANEL, ROOT as TREES

ROOT = Path('data/experiments/rp16-flu-delays/rises')
UNIT = np.array([5.,.0005])[:,None]


def reports(panel,data,season):
    dates = data['dates']
    np.testing.assert_array_equal(dates[:-1,1:],dates[1:,:3])
    np.testing.assert_array_equal(panel['locations'],data['locations'])
    issued = panel['issuance_dates'].astype('datetime64[D]')
    days = panel['dates'].astype('datetime64[D]')
    i = np.searchsorted(issued,dates[1:,0]-3)
    j = np.searchsorted(days,dates[:-1,0])
    np.testing.assert_array_equal(issued[i],days[j]+4)
    np.testing.assert_array_equal(days[j],dates[:-1,0])
    assert (days[j]+7==dates[1:,0]).all()
    k = [list(panel['target_names']).index(t) for t in data['targets']]
    raw = panel['asof_targets'][i,j][:,:,k].transpose(0,2,1)
    np.testing.assert_array_equal(np.isfinite(raw),data['age'][1:]==0)
    # The pooled tree input cache contains the original holiday network's
    # training-fold revision correction. Field 8 is the newest fourth-root level.
    with np.load(TREES/f'{season}-test.npz') as f:
        for key in ('locations','dates','targets'):
            np.testing.assert_array_equal(f[key],data[key])
        corrected = f['archived'][1:,0,:,:,8].astype(float)**4*f['unit']
    np.testing.assert_array_equal(np.isfinite(corrected),np.isfinite(raw))
    return raw,corrected


def update(draws,obs,noise,joint):
    z = np.log1p(draws/UNIT)
    for c in range(2):
        pred = z[:,0,c]
        mean = pred.mean(0)
        anomalies = pred-mean
        var = (anomalies**2).mean(0)
        gain = (z*anomalies[:,None,None]).mean(0)/(noise**2+var)
        if not joint:
            gain[:,1-c] = 0
        factor = 1/(1+noise/np.sqrt(noise**2+var))
        shift = np.log1p(obs[c]/UNIT[c])-mean-factor*anomalies
        z += gain*np.where(np.isfinite(obs[c]),shift,0)[:,None,None]
    x = np.expm1(z[:,1:])*UNIT
    x[:,:,0] = np.floor(x[:,:,0]+.5).clip(min=0)
    x[:,:,1] = x[:,:,1].clip(0,.25)
    assert np.isfinite(x).all()
    return x


def candidates(old,new,raw,corrected):
    yield 'previous',old[:,1:]
    yield 'fresh',new[:,:3]
    for noise in (.1,.2,.4):
        for label,obs in [('raw',raw),('corrected',corrected)]:
            for mode in ('own','joint'):
                x = update(old,obs,noise,mode=='joint')
                name = f'{label}-{mode}-{noise}'
                yield name,x
                yield 'mix-'+name,np.concatenate([new[:,:3],x])


def evaluate(paths,truth,valid,age,locations,past):
    rows = []
    for c in (0,1):
        h,l = np.nonzero(valid[:,c])
        state = locations[l]!='US'
        y = truth[h,c,l]
        x = paths[:,h,c,l]
        q = np.quantile(x,LEVELS,axis=0).T
        if c==0:
            q = np.floor(q+.5)
        d = scores(q,y,c==0)
        parts = dict(states=state,US=~state,both=state&(age[:,l]==0).all(0),
                     admissions_only=state&(age[0,l]==0)&(age[1,l]!=0),
                     rising=state&np.isfinite(past[c,l]))
        parts.update({f'h{j}':state&(h==j) for j in range(3)})
        for key,take in parts.items():
            if take.any():
                rows.append(dict(channel=c,group=key,n=take.sum(),**d[take].mean().to_dict()))
        take = valid[:,c].all(0)&(locations!='US')
        if not take.any():
            continue
        x = paths[:,:,c].transpose(2,0,1)[take]
        y = truth[:,c].T[take]
        i,j = x.argmax(2),y.argmax(1)
        timing = sum(((i<=h).mean(1)-(j<=h))**2 for h in (0,1))
        size = loss(np.quantile(x.max(2),LEVELS,axis=1).T,y.max(1))*(1 if c==0 else 100)
        _,large = reversals(x,c==0)
        _,actual = reversals(y,c==0)
        rows.append(dict(channel=c,group='three_weeks',n=take.sum(),peak_week_rps=timing.mean(),
                         peak_wis=size.mean(),large_brier=((large.mean(1)-actual)**2).mean()))
    return rows


def run(path,panel):
    season,rate = path.parent.name.split('-archived-')
    with np.load(path) as bank:
        data = {k:bank[k] for k in ['ed_paths','dates','targets','mask','locations','age','truth','past']}
    x = data['ed_paths']
    assert x.shape[1:]==(128,4,2,52)
    raw,corrected = reports(panel,data,season)
    rows = []
    for t in range(1,len(x)):
        for model,v in candidates(x[t-1],x[t],raw[t-1],corrected[t-1]):
            stats = evaluate(v,data['truth'][t,:3],data['mask'][t,:3],data['age'][t],data['locations'],data['past'][t])
            for row in stats:
                rows.append(dict(model=model,ref=data['dates'][t,0],season=season,rate=rate,
                                 target=data['targets'][row.pop('channel')],**row))
    return pd.DataFrame(rows)


def main():
    panel = for_hub(load(PANEL),'flusight')
    paths = sorted(ROOT.glob('*-archived-*/examples.npz'))
    assert len(paths)==4
    frames = []
    for path in paths:
        frames.append(run(path,panel))
        print(path,flush=True)
    d = pd.concat(frames)
    keys = ['season','target','group']
    assert d.groupby(keys+['ref']).n.nunique().eq(1).all()
    assert d.groupby(keys+['ref','model']).rate.nunique().eq(2).all()
    summary,tests = [],[]
    for key,g in d.groupby(keys):
        base = dict(zip(keys,key))
        cols = [c for c in ['wis','logwis','c90','c50','bias','width90','peak_week_rps','peak_wis','large_brier']
                if g[c].notna().all()]
        by = g.groupby(['ref','model'])[cols+['n']].mean().reset_index()
        total = by.groupby('model').n.sum()
        means = by[cols].mul(by.n,axis=0).groupby(by.model).sum().div(total,axis=0)
        summary.append(means.assign(n=total,**base).reset_index())
        if key[2] in ('states','three_weeks'):
            # Include all issues with no release as well. Both updates are then identities.
            assert by.groupby('ref').model.nunique().eq(d.model.nunique()).all()
            pairs = [(m,b) for m in by.model.unique() for b in ('previous','fresh') if m!=b]
            for metric in cols:
                if metric not in ('c90','c50','bias','width90'):
                    tests.extend(compare(by,pairs,metric,**base))
    s = pd.concat(summary)
    s.to_csv(OUT/'flu-update-paths.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'flu-update-paths-uncertainty.csv',index=False)
    print(s.query("group=='states' and model in ['fresh','previous','corrected-joint-0.2','mix-corrected-joint-0.2']").pivot(
        index=['target','season','n'],columns='model',values='wis').round(4).to_string())


if __name__=='__main__':
    main()

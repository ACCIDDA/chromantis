"""COVID ED when the last four consecutive reports show a rise and are one week late.

Reuse both rounds of fitted trees. Compare using the tree to shift the level
of the ED path with raising its weight in each week. The two rounds share
outcomes and the same neural networks. The 128 saved members are diagnostic.
"""
import numpy as np
import pandas as pd

from covid_ed import FOLDS, ROOT, SEASON, delayed_rises, weekly_models
from fall import OUT, scores
from fall_tasks import benchmark
from issue_uncertainty import compare
from strict import reference
from trajectory import direction, metrics


def evaluate(folder,s,v):
    source = benchmark('covid',v) if s==SEASON else reference('covid',s,v)
    with np.load(source) as f, np.load(folder/f'{v}-paths.npz') as z, np.load(folder/f'{v}-weekly.npz') as q:
        for k in ('locations','targets','dates','mask','age'):
            np.testing.assert_array_equal(f[k],z[k])
        fixed = dict(f,past=z['past'])
        staged = q['half'].copy()
        staged[:,:,:,1] = weekly_models(f,q)['later_equal'].swapaxes(0,1)
        tree = q['outages-7']
        arms = delayed_rises(fixed,staged,tree)
        take = np.isfinite(fixed['past'][:,1]) & (f['age'][:,1]==1) & (f['locations']!='US')
        for new in arms.values():
            np.testing.assert_array_equal(new[:,:,:,0],staged[:,:,:,0])
            assert not (new[:,:,:,1]!=staged[:,:,:,1]).any((0,2))[~take & (f['locations']!='US')].any()
        ok = f['mask'][:,:,1]
        i,h,l = np.nonzero(ok & (f['locations']!='US'))
        for k,p in dict(staged=staged,**arms,tree=tree).items():
            weekly = scores(p[:,i,h,1,l].T,f['truth'][i,h,1,l],False)
            yield 'all',weekly.assign(model=k,ref=f['dates'][i,0])
            changed = take[i,l]
            if changed.any():
                for group,m in [('late_rise',changed),('h0',changed&(h==0)),('later',changed&(h>=2))]:
                    yield group,weekly.loc[m].assign(model=k,ref=f['dates'][i[m],0])
        i,l = np.nonzero(take & ok.all(1))
        if not len(i):
            return
        y = f['truth'][i,:,1,l]
        past = fixed['past'][i,1,l]
        # All three saved excerpts use the same complete neural members.
        b = z['outages-7'][i,:,:,1,l]
        a = (z['half'][i,:,:,1,l]+b)/2
        def level(q):
            return q[len(q)//2,i,:,1,l].mean(1)
        ratio = level(arms['lag_scale'])/level(staged)
        assert np.isfinite(ratio).all()
        scaled = a*ratio[:,None,None]
        np.testing.assert_array_equal(a.argmax(-1),scaled.argmax(-1))
        for k,x in dict(staged=a,lag_scale=scaled,lag_mix=(a+b)/2,tree=b).items():
            data = metrics(x,y,False).assign(**direction(x,y,past,False))
            yield 'paths',data.assign(model=k,ref=f['dates'][i,0])


def main():
    summaries,tests = [],[]
    for root in (ROOT,ROOT.with_name(ROOT.name+'-confirm')):
        for s in FOLDS+([SEASON] if root!=ROOT else []):
            for v in (['archived','thursday'] if s==SEASON else ['archived']):
                parts = {}
                for group,g in evaluate(root/f'covid-{s}',s,v):
                    parts.setdefault(group,[]).append(g)
                for group,frames in parts.items():
                    d = pd.concat(frames,ignore_index=True)
                    info = dict(season=s,view=v,trees=root.name,group=group)
                    by = d.groupby('model')
                    cols = (['peak_wis','peak_week_rps','direction_rps','large_brier','change_wis']
                            if group=='paths' else ['wis','bias','c50','c90'])
                    summary = by[cols].mean().assign(**info,n=by.size(),issues=by.ref.nunique())
                    summaries.append(summary.reset_index())
                    if d.ref.nunique()<5:
                        continue
                    dates = pd.date_range(d.ref.min(),d.ref.max(),freq='7D')
                    idx = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
                    grouped = d.groupby(['ref','model'])
                    x = grouped[cols].mean().assign(n=grouped.size()).reindex(idx,fill_value=0).reset_index()
                    for metric in (cols if group=='paths' else ['wis']):
                        pairs = [(k,'staged') for k in ('lag_scale','lag_mix','tree')]
                        for row in compare(x,pairs,metric,**info):
                            tests.append(dict(row,issues=d.ref.nunique()))
    data = pd.concat(summaries,ignore_index=True)
    data.to_csv(OUT/'covid-late-rise.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'covid-late-rise-sensitivity.csv',index=False)
    print(data.query("group in ['late_rise','all']").pivot(index=['season','trees','view','group','issues','n'],
          columns='model',values='wis').round(6).to_string())


if __name__=='__main__':
    main()

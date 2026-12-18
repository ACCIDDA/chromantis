"""Does a forecast revision for the same target week predict another change?

Use archived Wednesday forecasts only. For revision-based adjustments, the
two reports must both be current or at most a week late. Never update from revised truth.
Weekly scores use the full 23 quantiles. The path pilot uses the same 128
complete, paired draws for every adjustment. Neither transforms the nowcast.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ed_trees import forecasts
from fall import MED, OUT, scores
from gap_blend import combination
from issue_uncertainty import compare
from trajectory import direction, metrics
from widths import forecasts as fixed_weekly

ROOT = Path('data/experiments')
STUDIES = dict(flu=('flu-delays','ed_paths'),rsv=('rsv-paths','changes'),covid=('covid-turns','random_trend'))
UNIT = np.array([5.,.0005])[:,None]


def inputs(disease,season):
    study,method = STUDIES[disease]
    root = ROOT/('rp16-'+study)
    fixed,models = fixed_weekly(disease,season)
    with np.load(root/'rises'/f'{season}-archived-base'/'examples.npz') as f:
        for k in ('dates','locations','age','targets','mask','truth'):
            np.testing.assert_array_equal(fixed[k],f[k])
        draws = f[method]
        fixed['past'] = f['past']
    if disease=='flu':
        trees = forecasts(season,'archived',fixed)
        q = trees['mix'].copy()
        for c,arm in enumerate(('both','ed')):
            with np.load(root/'paired'/f'base.weekly.{arm}'/f'flu-{season}-archived.npz') as f:
                for k in ('dates','locations','targets'):
                    np.testing.assert_array_equal(f[k],fixed[k])
                q[:,:,:,c] = combination(fixed,models,trees,f['q'])[:,:,:,c]
    else:
        q = models['half_admissions_neighbors_ed' if disease=='rsv' else 'covid_admissions_half_ed']
    # Check the complete weekly forecasts against the ones used to produce draws.
    ref = pd.read_csv(OUT/f'rp16-{study}-rises-weekly.csv')
    ref = ref.query("season==@season and inputs=='archived' and rate=='base' and group=='states'")
    if disease=='flu':
        ref = ref[ref.model=='new_weekly']
    for c,target in enumerate(fixed['targets']):
        use = fixed['mask'][:,:,c] & (fixed['locations']!='US')
        score = scores(q[:,:,:,c][:,use].T,fixed['truth'][:,:,c][use],c==0).wis.mean()
        np.testing.assert_allclose(score,ref.loc[ref.target==target,'wis'].item())
    return fixed,q,draws


def candidates(median,dates,age):
    np.testing.assert_array_equal(dates[1:,:3],dates[:-1,1:])
    z = np.log(median+UNIT)
    # Log revision on the three overlapping Saturdays. An update to the
    # forecast slope is measured from the first to the third shared week.
    change = np.zeros_like(z[:,:3])
    change[1:] = z[1:,:3]-z[:-1,1:]
    ok = np.zeros_like(age,dtype=bool)
    ok[1:] = np.isin(age[1:],[0,1]) & np.isin(age[:-1],[0,1])
    signal = dict(level=change.mean(1),slope=change[:,2]-change[:,0],early=change[:,0])
    yield 'unchanged',np.zeros_like(z)
    ramp = np.arange(4)[None,:,None,None]/3
    for key,value in signal.items():
        # Compare the local revision to a common component. One vote per state
        # and DC, no additional vote for the directly forecast US series.
        clipped = value.clip(-.4,.4)
        mass = ok[:,:,:-1].sum(-1,keepdims=True)
        total = np.where(ok,clipped,0)[:,:,:-1].sum(-1,keepdims=True)
        pooled = np.where(mass>=26,total/mass.clip(min=1),0)
        for region,x in [('state',clipped),('common',pooled)]:
            for weight in (-1.,-.5,.5,1.):
                yield f'{key}-{region}-{weight:+g}',ramp*weight*np.where(ok,x,0)[:,None]
    # A simpler comparison dampens the forecast slope whenever it is steep.
    for weight in (.25,.5):
        yield f'flatten-{weight:g}',weight*(z[:,:1]-z)


def adjust(x,offset):
    out = ((x+UNIT)*np.exp(offset)-UNIT).clip(min=0)
    out[...,0,:] = np.floor(out[...,0,:]+.5)
    out[...,1,:] = out[...,1,:].clip(max=1)
    return np.where(offset==0,x,out)


def pilot(disease,season):
    fixed,q,draws = inputs(disease,season)
    info = dict(season=season,disease=disease)
    rows = []
    for name,offset in candidates(q[MED],fixed['dates'],fixed['age']):
        quantiles = adjust(q,offset)
        np.testing.assert_array_equal(quantiles[:,:,0],q[:,:,0])
        for c,target in enumerate(fixed['targets']):
            valid = fixed['mask'][:,:,c] & (fixed['locations']!='US')
            current = (fixed['age'][:,0]==0) if disease=='covid' else np.ones_like(valid[:,0])
            valid &= current[:,None]
            i,h,l = np.nonzero(valid)
            y = fixed['truth'][i,h,c,l]
            stat = scores(quantiles[:,i,h,c,l].T,y,c==0)
            late = h>=2
            rows.append(stat[late].assign(ref=fixed['dates'][i[late],0],group='late',target=target,model=name,**info))
            i,l = np.nonzero(valid.all(1)&np.isfinite(fixed['past'][:,c]))
            obs = fixed['truth'][i,:,c,l]
            x = draws[i,:,:,:,l]
            tilt = offset[i,:,:,l]
            v = adjust(x[...,None],tilt[:,None,:,:,None])[...,0][:,:,:,c]
            np.testing.assert_array_equal(v[:,:,0],x[:,:,0,c])
            st = metrics(v,obs,c==0)
            st = st.assign(**direction(v,obs,fixed['past'][i,c,l],c==0))
            rows.append(st.assign(ref=fixed['dates'][i,0],group='rise',target=target,model=name,**info))
    d = pd.concat(rows)
    keys = ['disease','season','target','group','model']
    by = d.groupby(keys)
    table = by.mean(numeric_only=True).assign(n=by.size(),issues=by.ref.nunique())
    assert table.groupby(level=keys[:-1]).n.nunique().eq(1).all()
    tests = []
    for (target,group),g in d.groupby(['target','group']):
        by = g.groupby(['ref','model'])
        idx = pd.MultiIndex.from_product([pd.date_range(g.ref.min(),g.ref.max(),freq='7D'),g.model.unique()],names=['ref','model'])
        means = by.mean(numeric_only=True).assign(n=by.size()).reindex(idx,fill_value=0).reset_index()
        for metric in (['wis','logwis'] if group=='late' else ['direction_rps','peak_week_rps','change_wis']):
            if g[metric].isna().any():
                continue
            pairs = [(m,'unchanged') for m in g.model.unique() if m!='unchanged']
            tests.extend(compare(means,pairs,metric,**info,target=target,group=group))
    return table,pd.DataFrame(tests)


if __name__=='__main__':
    tables,tests = [],[]
    for disease in STUDIES:
        for season in ('2024-2025','2025-2026'):
            a,b = pilot(disease,season)
            tables.append(a)
            tests.append(b)
            print(disease,season,len(a),flush=True)
    pd.concat(tables).to_csv(OUT/'revisions-pilot.csv')
    pd.concat(tests).to_csv(OUT/'revisions-pilot-sensitivity.csv',index=False)

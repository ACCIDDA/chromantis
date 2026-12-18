"""Can revisions already visible on a Wednesday help detect a rise in the recent past?"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from fall import OUT
from fall_inputs import snapshots, SEASON
from fall_tasks import benchmark
from issue_uncertainty import compare
from strict import reference
from visible_rises import STUDIES, UNIT


def rise(y,age):
    recent = np.where(age[:,None]==0,y[:,1:],y[:,:4])
    early = recent[:,:2].mean(1)
    delta = recent[:,2:].mean(1)-early
    return delta,delta>=np.maximum(.1*early,UNIT)


def adjust(values,issued,w,idx,days):
    # No revised targets or evaluation labels enter this function.
    current = values[w[:,None],idx].transpose(0,1,3,2)
    yield 'raw',current
    for rate in (.025,.05,.1,.15,.2):
        z = current.copy()
        z[:,-1] *= 1+rate
        yield f'latest{rate}',z
        z = z.copy()
        z[:,-2] *= 1+rate/2
        yield f'both{rate}',z
    for weeks in (4,8,16):
        # Compare prior Wednesdays' as-released values with those same
        # weeks as currently reported. Match the age of each input week.
        shifts = np.arange(4,4+weeks)
        past = idx[:,None,:]-shifts[:,None]
        origins = issued[w,None]-7*shifts
        orig = np.searchsorted(issued,origins)
        np.testing.assert_array_equal(issued[orig],origins)
        assert (orig<w[:,None]).all() and past.min()>=0
        np.testing.assert_array_equal(days[past],days[idx[:,None,:]]-7*shifts[:,None])
        assert (days[past]<=origins[:,:,None]-4).all()
        before = values[orig[:,:,None],past].transpose(0,1,2,4,3)
        after = values[w[:,None,None],past].transpose(0,1,2,4,3)
        z = np.log((after+UNIT)/(before+UNIT))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore','All-NaN slice encountered')
            local = np.nanmedian(z,axis=1)
            pooled = np.nanmedian(np.nanmedian(z[...,:-1],axis=-1),axis=1)[...,None]
        pooled = np.nan_to_num(pooled)
        local = np.where(np.isfinite(z).sum(1)>=3,local,pooled)
        for name,factor in [('pooled',pooled),('local',local),('half',(local+pooled)/2)]:
            corrected = ((current+UNIT)*np.exp(factor.clip(-.4,.4))-UNIT).clip(min=0)
            yield f'{name}{weeks}',np.where(factor==0,current,corrected)


def audit(panel,fixed,season):
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    ref = fixed['dates'][:,0]
    issue = ref-3
    w = np.searchsorted(issued,issue)
    history = ref[:,None]-7*np.arange(5,0,-1)
    idx = np.searchsorted(days,history)
    np.testing.assert_array_equal(issued[w],issue)
    np.testing.assert_array_equal(days[idx],history)
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    assert fixed['locations'][-1]=='US'
    tc = [list(panel['target_names']).index(k) for k in fixed['targets']]
    age = fixed['age']
    truth = panel['targets'][idx][:,:,:,tc].transpose(0,1,3,2)
    delta,observed = rise(truth,age)
    raw = panel['asof_targets'][:,:,:,tc]
    for name,y in adjust(raw,issued,w,idx,days):
        est,predicted = rise(y,age)
        valid = np.isin(age,[0,1]) & np.isfinite(est) & np.isfinite(delta) & (fixed['locations']!='US')
        if name=='raw':
            expected = valid
        np.testing.assert_array_equal(valid,expected)
        for c,target in enumerate(fixed['targets']):
            groups = dict(all=valid[:,c])
            if season!=SEASON:
                groups['four_outcomes'] = valid[:,c]&fixed['mask'][:,:,c].all(1)
            for group,mask in groups.items():
                i,l = np.nonzero(mask)
                actual,pred = observed[i,c,l],predicted[i,c,l]
                error = np.abs(est[i,c,l]-delta[i,c,l])*(1 if c==0 else 100)
                d = pd.DataFrame(dict(ref=issue[i],n=1,caught=pred&actual,missed=~pred&actual,
                                      false=pred&~actual,errors=pred!=actual,mae=error))
                yield d.groupby('ref').sum().assign(season=season,target=target,model=name,group=group).reset_index()


def fall(disease):
    # Each Wednesday uses its own saved panel, including its then-visible
    # record of previous releases. Only evaluation uses the December 16 panel.
    hub = 'flusight' if disease=='flu' else disease
    labels = load('data/operational-20261216/processed/panel-coverage.npz')
    assert str(labels['dates'][-1])=='2026-12-12'
    records = pd.read_csv(OUT/'fall-inputs.csv').query('disease==@disease')
    with np.load(benchmark(disease,'archived')) as f:
        fixed = dict(f)
    for i,ep in enumerate(snapshots(disease)):
        day = ep['issuance']
        rows = records[records.issue==day]
        file = Path('data/operational-'+day.replace('-',''))/'processed'/rows.dataset.unique().item()
        assert sha256(file)==rows.dataset_sha256.unique().item()
        panel = for_hub(load(file),hub)
        np.testing.assert_array_equal(panel['locations'],labels['locations'])
        np.testing.assert_array_equal(panel['target_names'],labels['target_names'])
        w = np.searchsorted(panel['issuance_dates'].astype(str),day)
        assert panel['forecast_cutoff_utc'][w]==ep['forecast_cutoff_utc']
        tc = [list(panel['target_names']).index(k) for k in fixed['targets']]
        context = np.searchsorted(panel['dates'].astype(str),ep['context_dates'])
        raw = panel['asof_targets'][w,context][:,:,tc].transpose(0,2,1)
        np.testing.assert_array_equal(np.isfinite(raw),ep['available'])
        np.testing.assert_array_equal(np.nan_to_num(raw),ep['values'])
        positions = np.searchsorted(labels['dates'],panel['dates'])
        np.testing.assert_array_equal(labels['dates'][positions],panel['dates'])
        panel = dict(panel,targets=labels['targets'][positions])
        window = dict(fixed,dates=fixed['dates'][i:i+1],age=fixed['age'][i:i+1])
        yield from audit(panel,window,SEASON)


def plot(totals):
    import matplotlib.pyplot as plt

    data = totals.reset_index().query("group=='all' and model in ['raw','half16'] and season!=@SEASON")
    fig,axes = plt.subplots(1,2,figsize=(11,6.6),sharey=True)
    fig.subplots_adjust(left=.17,right=.97,bottom=.32,top=.76,wspace=.14)
    fig.text(.055,.91,'Detecting a rise in ED visits before reports are revised',fontsize=18,weight='bold')
    fig.text(.055,.85,'Errors per 1,000 state and DC assessments across flu, RSV and COVID. Shorter bars are better.',fontsize=11)
    for ax,(season,g) in zip(axes,data[data.target.str.startswith('nssp')].groupby('season'),strict=True):
        y = np.arange(2)
        v = g.groupby('model')[['missed','false','n']].sum().loc[['raw','half16']]
        misses = 1000*v.missed/v.n
        alarms = 1000*v.false/v.n
        ax.barh(y,misses,color='#21586b',height=.45,label='Missed rises')
        ax.barh(y,alarms,left=misses,color='#de8039',height=.45,label='False alarms')
        for i,total in enumerate(misses+alarms):
            ax.text(total+.6,i,f'{total:.1f}',va='center',fontsize=10)
        ax.set_xlim(0,30)
        ax.set_yticks(y,['As reported','Adjusted for\nrecent revisions'])
        ax.set_ylim(1.6,-.6)
        ax.set_title(f'{season[:4]}–{season[-2:]}   ·   {v.n.iloc[0]:,} assessments',pad=10,fontsize=11)
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.235),frameon=False,ncol=2)
    fig.text(.055,.18,
        'A rise requires the latest two-week average ED share to exceed the preceding average by at least 10% and 0.05 percentage points.\n'
        'Each issue uses four consecutive reports available at the archived deadline, allowing one week of delay. The adjustment averages local\n'
        'and cross-state median log revisions for the same reporting age from 16 earlier issues, four to nineteen weeks back. Revised histories\n'
        'determine which rises actually occurred. This retrospective check measures detection of recent changes. It does not score future weeks.',
        fontsize=9.5,va='top',linespacing=1.4)
    fig.savefig(OUT/'rise-alerts.png',dpi=165)


def main():
    rows,tests = [],[]
    for disease in STUDIES:
        problem = Problem.load(f'problems/us-{disease}-short-term-coverage.json')
        panel = for_hub(load(problem.panel),'flusight' if disease=='flu' else disease)
        for s in problem.folds:
            with np.load(reference(disease,s)) as f:
                rows.extend(audit(panel,dict(f),s))
        rows.extend(fall(disease))
    d = pd.concat(rows,ignore_index=True)
    keys = ['season','target','group']
    for key,g in d.groupby(keys):
        if key[0]==SEASON:
            continue
        dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
        ix = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
        means = g[['errors','mae']].div(g.n,axis=0).assign(ref=g.ref,model=g.model,n=g.n)
        full = means.set_index(['ref','model']).reindex(ix,fill_value=0).reset_index()
        pairs = [(k,'raw') for k in g.model.unique() if k!='raw']+[('half16','both0.025')]
        for metric in ('errors','mae'):
            tests.extend(compare(full,pairs,metric,**dict(zip(keys,key))))
    pd.DataFrame(tests).to_csv(OUT/'rise-alerts-uncertainty.csv',index=False)
    by = d.groupby(keys+['model'])
    totals = by[['n','caught','missed','false','errors','mae']].sum()
    totals.mae /= totals.n
    totals.assign(issues=by.size()).to_csv(OUT/'rise-alerts.csv')
    plot(totals)
    print(totals.reset_index().query("group=='all' and model in ['raw','half16']").round(5).to_string(index=False))


if __name__=='__main__':
    main()

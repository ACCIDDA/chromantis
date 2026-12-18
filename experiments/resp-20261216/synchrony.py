"""How many states will turn together after an observed rise?

Count only jurisdictions selected by the four reports visible at issue.
If any selected jurisdiction lacks an outcome, skip this entire issue.
Compare actual joint paths with the exact distribution implied by treating
those same state paths as independent. No simulated independent samples.
"""

import numpy as np
import pandas as pd

from fall import OUT
from issue_uncertainty import compare


def distributions(event):
    n = event.shape[1]
    joint = np.bincount(event.sum(1),minlength=n+1)/len(event)
    product = np.ones(1)
    for p in event.mean(0):
        product = np.convolve(product,[1-p,p])
    # Breaking links between states cannot affect the expected count.
    np.testing.assert_allclose(np.arange(n+1)@(joint-product),0.,atol=1e-10)
    return {'joint':joint,'independent':product}


def decline_limits(draws):
    """Bounds on the expected number declining, keeping each two-week block intact.

    At any threshold t, early values <= t in excess of late values < t cannot
    decline. Conversely, late values <= t in excess of early values <= t
    must decline. The largest such shortages give the sharp per-state bounds
    by sorted matching. Summing gives outer bounds for a spatially linked
    forecast. They bound the expectation, never the actual count.
    """
    early = np.sort(draws[:,:2].mean(1),axis=0).T
    late = np.sort(draws[:,2:].mean(1),axis=0).T
    k = np.arange(1,len(draws)+1)
    lower,upper = 0,draws.shape[2]*len(draws)
    for u,v in zip(early,late,strict=True):
        lower += (k-np.searchsorted(u,v,'right')).max()
        upper -= (k-np.searchsorted(v,u,'left')).max()
    return lower/len(draws),upper/len(draws)


def evaluate(x,fixed,i,past,model):
    assert x.shape[1:]==(4,2,52) and fixed['locations'][-1]=='US'
    for c,target in enumerate(fixed['targets']):
        use = np.isfinite(past[c]) & (fixed['locations']!='US')
        n = use.sum()
        if n<10 or not fixed['mask'][i,:,c][:,use].all():
            continue
        y = fixed['truth'][i,:,c][:,use]
        z = x[:,:,c][:,:,use]
        change = z[:,2:].mean(1)-z[:,:2].mean(1)
        actual = y[2:].mean(0)-y[:2].mean(0)
        delta = past[c,use]
        assert (delta>0).all()
        for event,flag,observed in [('decline',change<0,actual<0),('continue',change>=delta,actual>=delta)]:
            count = observed.sum()
            bounds = {}
            if event=='decline':
                low,high = decline_limits(z)
                assert low<=flag.sum()/len(z)<=high
                bounds = dict(min_expected=low,max_expected=high)
            for link,pmf in distributions(flag).items():
                cdf = np.cumsum(pmf)
                lo,med,hi = np.searchsorted(cdf,[.05,.50,.95])
                chance = pmf[n//2+1:].sum()
                # Normalize by the number of eligible states, one vote per issue.
                crps = ((cdf[:-1]-(np.arange(n)>=count))**2).mean()
                yield dict(ref=fixed['dates'][i,0],target=target,model=model,event=event,link=link,
                           members=len(x),n=n,actual=count,lo=lo,median=med,hi=hi,
                           expected=flag.mean(0).sum(),crps=crps,majority=chance,
                           brier=(chance-(count>n/2))**2,covered=lo<=count<=hi,width=(hi-lo)/n,
                           lower=cdf[count],upper=pmf[count:].sum(),**bounds)


def summarize(frames,name):
    d = pd.concat(frames,ignore_index=True)
    keys = ['season','inputs','rate','target','event']
    cases = d.groupby(keys+['ref'])
    assert cases[['actual','n']].nunique().eq(1).all().all()
    assert not d.duplicated(keys+['ref','model','link']).any()
    assert cases.size().groupby(level=keys).nunique().eq(1).all()
    prefix = name.removesuffix('-synchrony')+'-synchrony'
    d.to_csv(OUT/f'{prefix}-issues.csv',index=False)
    by = d.groupby(keys+['model','link'])
    stat = by[['crps','brier','covered','width']].mean().assign(issues=by.size(),windows=by.n.sum())
    stat.to_csv(OUT/f'{prefix}.csv')
    if name=='rp16-flu-synchrony':
        tests = []
        for values,g in d[d.link=='joint'].groupby(keys):
            g = g.assign(ref=pd.to_datetime(g.ref),n=1)
            dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
            if g.ref.nunique()<5:
                continue
            idx = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
            full = g.set_index(['ref','model'])[['n','crps']].reindex(idx,fill_value=0).reset_index()
            pairs = [(m,'baseline_native' if m.endswith('_native') else 'baseline')
                     for m in g.model.unique() if m not in ('baseline','baseline_native')]
            pairs.extend([('mixed','local'),('mixed','collective'),('mixed','mixed_fixed')])
            for row in compare(full,pairs,'crps',**dict(zip(keys,values))):
                tests.append(dict(row,issues=g.ref.nunique()))
        pd.DataFrame(tests).to_csv(OUT/f'{prefix}-uncertainty.csv',index=False)
    return d


def retained():
    from revisions import STUDIES, ROOT
    for study,k in STUDIES.values():
        for season in ['2024-2025','2025-2026']:
            with np.load(ROOT/('rp16-'+study)/'rises'/f'{season}-archived-base'/'examples.npz') as f:
                fixed = {key:f[key] for key in ('locations','dates','targets','age','truth','mask','past')}
                x = f[k]
            assert x.shape[1]==128
            rows = [r for i,z in enumerate(x) for r in evaluate(z,fixed,i,fixed['past'][i],k)]
            yield pd.DataFrame(rows).assign(season=season,rate='base',inputs='archived')


def plot(d,name,model):
    import matplotlib.pyplot as plt

    g = d[(d.target=='nhsn_flu_admissions')&(d.event=='decline')&(d.inputs=='archived')&
          (d.rate=='base')&(d.model==model)].copy()
    g['issue'] = pd.to_datetime(g.ref)-pd.Timedelta(days=3)
    n = g.members.unique().item()
    fig,axes = plt.subplots(1,2,figsize=(11,6.8),sharey=True)
    fig.subplots_adjust(left=.085,right=.97,bottom=.31,top=.765,wspace=.10)
    fig.text(.05,.917,'Flu admissions   /   How widespread will the downturn be?',fontsize=18,weight='bold')
    fig.text(.05,.859,'Among states and DC reporting a rise, how many see lower admissions in the last two forecast weeks than the first two?',fontsize=10)
    for ax,(season,part) in zip(axes,g.groupby('season'),strict=True):
        start = pd.Timestamp(season[:4]+'-12-01')
        end = pd.Timestamp(season[-4:]+'-01-31')
        part = part[part.issue.between(start,end)]
        for link,color,label in [('joint','#97c9c7','Paired paths, 90% range'),('independent','#dcc0a2','Assuming independent states, 90% range')]:
            v = part[part.link==link].sort_values('issue')
            ax.fill_between(v.issue,v.lo,v.hi,color=color,alpha=.86,label=label)
        v = part[part.link=='joint'].sort_values('issue')
        ax.plot(v.issue,v.expected,color='#075e61',ls='--',lw=2,label='Expected count')
        ax.plot(v.issue,v.actual,color='#172639',marker='o',ms=5,lw=2.2,label='Observed count')
        ax.set_title(season[:4]+'–'+season[-2:]+'   ·   Wednesday issue date',fontsize=11,pad=11)
        ax.set_xticks(v.issue[::2],v.issue.dt.strftime('%b %-d')[::2])
        ax.set_ylim(-1,53)
        ax.set_yticks(range(0,51,10))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',alpha=.22)
    axes[0].set_ylabel('States and DC with declining admissions')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.232),ncol=4,frameon=False,fontsize=9)
    fig.text(.05,.177,
        f'Each forecast uses {n:,} complete draws. A rise requires two-week mean admissions to increase by at least 10% and five admissions.\n'
        'The holiday network learned from simulated preliminary histories with extra ED delays and revised admission and ED labels on the\n'
        'other three seasons of 2022–23 through 2025–26. Weekly admissions use equal weights on B7 and the holiday model when both\n'
        'reports are current, or trees and a network trained with reporting gaps otherwise. Archived Wednesday inputs retain gaps. Only\n'
        'issues with at least ten rising jurisdictions and complete outcomes are shown. Treating states independently preserves the mean.',
        va='top',fontsize=9.3,linespacing=1.38)
    fig.savefig(OUT/(name.removesuffix('-synchrony')+'-synchrony.png'),dpi=165)


if __name__=='__main__':
    name = 'rp16-pilot'
    data = summarize(retained(),name)
    plot(data,name,'ed_paths')

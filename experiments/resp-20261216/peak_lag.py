"""Do paired ED and admission paths predict the difference between their four-week peak dates?"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fall import OUT
from issue_uncertainty import compare


def scores(draws,fixed,i,past,template):
    # Each joint draw predicts the first maximum of both targets. The product
    # uses all pairs of intact ED and admission paths, breaking only their link.
    use = fixed['mask'][i].all((0,1))
    if not use.any():
        return []
    assert draws.shape[1:]==(4,2,len(use))
    assert 'admissions' in fixed['targets'][0] and 'proportion' in fixed['targets'][1]
    actual = fixed['truth'][i][:,:,use].argmax(axis=0).T
    peaks = draws[:,:,:,use].argmax(axis=1)
    n = len(draws)
    codes = 16*np.arange(use.sum()) + 4*peaks[:,0] + peaks[:,1]
    joint = np.bincount(codes.ravel(),minlength=16*use.sum()).reshape(-1,4,4)/n
    independent = joint.sum(1,keepdims=True)*joint.sum(2,keepdims=True)
    lag = np.arange(4)[:,None]-np.arange(4)
    observed = actual[:,0]-actual[:,1]
    outcome = (actual[:,0,None,None]==np.arange(4)[:,None]) & (actual[:,1,None,None]==np.arange(4))
    rows = []
    for name,p in [('paired',joint),('independent',independent)]:
        rps = sum((p[:,lag<=j].sum(1)-(observed<=j))**2 for j in range(-3,3))
        same = p[:,lag==0].sum(1)
        rows.append(pd.DataFrame(dict(ref=fixed['dates'][i,0],location=fixed['locations'][use],
            template=template,model=name,members=n,rising=np.isfinite(past[:,use]).any(0),
            lag_rps=rps,same_brier=(same-(observed==0))**2,joint_brier=((p-outcome)**2).sum((1,2)),
            same_prob=same,same_actual=observed==0,lag_mean=(p*lag).sum((1,2)),lag_actual=observed)))
    return rows


def summarize(frames,dest,alternatives=()):
    summary,tests,paired = [],[],[]
    for info,d in frames:
        for area,g in d.groupby(np.where(d.location=='US','US','states')):
            for name,take in [('all',g),('rising',g[g.rising])]:
                if take.empty:
                    continue
                meta = dict(**info,group=name,area=area)
                by = take.groupby(['template','model'])
                cols = ['lag_rps','same_brier','joint_brier','same_prob','same_actual','lag_mean','lag_actual']
                table = by[cols].mean().assign(n=by.size(),issues=by.ref.nunique(),members=by.members.first(),**meta)
                summary.append(table.reset_index())
                if area!='states':
                    continue
                if alternatives:
                    linked = take[take.model=='paired']
                    by = linked.groupby(['ref','template'])
                    dates = pd.date_range(linked.ref.min(),linked.ref.max(),freq='7D')
                    idx = pd.MultiIndex.from_product([dates,linked.template.unique()],names=['ref','model'])
                    means = by[cols].mean().assign(n=by.size()).reindex(idx,fill_value=0).reset_index()
                    for metric in cols[:3]:
                        for row in compare(means,[(k,'ed_paths') for k in alternatives],metric,**meta):
                            paired.append(dict(row,issues=linked.ref.nunique()))
                for template,x in take.groupby('template'):
                    assert x.groupby(['location','ref']).model.nunique().eq(2).all()
                    by = x.groupby(['ref','model'])
                    dates = pd.date_range(x.ref.min(),x.ref.max(),freq='7D')
                    idx = pd.MultiIndex.from_product([dates,['paired','independent']],names=['ref','model'])
                    means = by[cols].mean().assign(n=by.size()).reindex(idx,fill_value=0).reset_index()
                    for metric in cols[:3]:
                        for row in compare(means,[('paired','independent')],metric,template=template,**meta):
                            tests.append(dict(row,issues=x.ref.nunique()))
    pd.concat(summary).to_csv(OUT/f'{dest}-peak-lag.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{dest}-peak-lag-uncertainty.csv',index=False)
    if paired:
        pd.DataFrame(paired).to_csv(OUT/f'{dest}-peak-lag-trends.csv',index=False)


def retained(study):
    # Discovery check on saved members only. Future rises jobs score all members.
    root = Path('data/experiments')/study/'rises'
    for path in sorted(root.glob('*-archived-*/examples.npz')):
        season,rate = path.parent.name.split('-archived-')
        with np.load(path) as f:
            data = dict(f)
        rows = []
        for name in ('previous','new_weekly','ed_paths','both_paths'):
            for i,z in enumerate(data[name]):
                rows.extend(scores(z,data,i,data['past'][i],name))
        yield dict(season=season,inputs='archived',rate=rate),pd.concat(rows,ignore_index=True)


def december(study):
    import matplotlib.pyplot as plt

    root = Path('data/experiments')/study/'rises'
    rows = []
    for path in sorted(root.glob('*-archived-base/examples.npz')):
        with np.load(path) as bank:
            dates = pd.DatetimeIndex(bank['dates'][:,0])-pd.Timedelta(days=3)
            i = np.flatnonzero(dates.month==12)[1]
            x = bank['ed_paths'][i]
            assert bank['mask'][i].all()
            m,h,l = np.indices((len(x),4,x.shape[-1])).reshape(3,-1)
            rows.append(pd.DataFrame(dict(issue=dates[i].date(),member=bank['member'][m],
                location=bank['locations'][l],week_end=bank['dates'][i,h],
                admissions=x[m,h,0,l].astype(int),ed_percent=100*x[m,h,1,l],
                observed_admissions=bank['truth'][i,h,0,l].astype(int),
                observed_ed_percent=100*bank['truth'][i,h,1,l])))
    d = pd.concat(rows,ignore_index=True)
    assert d.groupby(['issue','member']).size().eq(4*52).all()
    d.to_csv(OUT/f'{study}-joint-december.csv.gz',index=False,float_format='%.9g')
    fig,axes = plt.subplots(2,2,figsize=(12,8.4))
    fig.subplots_adjust(top=.79,left=.1,right=.97,bottom=.24,hspace=.34,wspace=.2)
    fig.text(.05,.925,'Do flu admissions and ED visits crest together?',fontsize=19,weight='bold',color='#123251')
    fig.text(.05,.872,'North Carolina  /  Each color follows one draw across both charts in a row. Black shows the revised observations.',fontsize=11)
    colors = ['#047771','#c65122','#4662b5','#803e8d']
    for row,(issue,g) in enumerate(d[d.location=='NC'].groupby('issue')):
        for col,key in enumerate(('admissions','ed_percent')):
            ax = axes[row,col]
            for j,(_,v) in enumerate(g.groupby('member',sort=False)):
                if j==20:
                    break
                ax.plot(range(4),v[key],color=colors[j] if j<4 else '#bdcbd8',lw=1.9 if j<4 else 1,
                        zorder=2 if j<4 else 1,alpha=1 if j<4 else .65)
            truth = g.drop_duplicates('week_end')
            ax.plot(range(4),truth['observed_'+key],color='#121c2c',lw=2.4,marker='o',ms=5,zorder=3)
            ax.set_xticks(range(4),truth.week_end.dt.strftime('%b %d'))
            ax.set_ylim(bottom=0)
            ax.grid(axis='y',alpha=.18)
            ax.tick_params(length=0,pad=5)
            ax.spines[:].set_visible(False)
            if row==0:
                ax.set_title(['Hospital admissions','Flu share of ED visits (%)'][col],weight='bold',pad=11)
            if col==0:
                ax.set_ylabel(issue.strftime('Issued %b %d, %Y'),labelpad=12)
    fig.text(.05,.155,
        'The holiday network learned from simulated preliminary reports and revised admissions and ED labels in the other three seasons of\n'
        '2022–23 through 2025–26. Training hid the latest ED report half the time. Wednesday replays left missing reports unavailable.\n'
        'Each chart shows 20 of 4,096 draws. Weekly ED quantiles average 50% pooled trees, 25% B7 and 25% of this network. Admissions use\n'
        'equal B7 and original holiday weights when current, otherwise equal trees and a network trained with both ED delays and outages.\n'
        'Both targets retain the same member across weeks. The 2024 example uses a later training season. The 2025 example uses only earlier data.',
        fontsize=9.7,va='top',linespacing=1.4)
    fig.savefig(OUT/f'{study}-joint-december.png',dpi=165)


if __name__=='__main__':
    summarize(retained(sys.argv[1]),sys.argv[1]+'-retained')
    december(sys.argv[1])

"""Archived November 2026 COVID paths, paired seed effects and size breakdown."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from fall import OUT, scores
from fall_tasks import benchmark
from refit import sampled_quantiles
from seasons import POP
from trajectory import round_draws

ROOT = Path('data/experiments/rp16-covid-refit/fall')


def read(f,rate,arm):
    xs = []
    for seed in range(576,584):
        path = ROOT/f'growth.{rate}.paths.changes.{arm}'/'archived'/f's{seed}.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['locations'],f['locations'])
            np.testing.assert_array_equal(z['target_dates'].astype('datetime64[D]'),f['dates'])
            np.testing.assert_array_equal(z['target_names'],f['targets'])
            assert z['seed']==seed and z['samples'].shape==(9,512,4,2,52)
            xs.append(z['samples'])
    return round_draws(np.concatenate(xs,axis=1),'covid')


def breakdown(f,q,**info):
    i,h,l = np.nonzero(f['mask'][:,:,0])
    loc = f['locations'][l]
    state = loc!='US'
    size = POP.loc[loc].to_numpy()>=1e7
    take = dict(states=state,large=state&size,smaller=state&~size,US=~state,
                current=state&(f['age'][i,0,l]==0),delayed=state&(f['age'][i,0,l]>0))
    take.update({f'h{j}':state&(h==j) for j in range(4)})
    take.update({str(f['dates'][j,0]-3):state&(i==j) for j in np.unique(i)})
    pred = q[:,i,h,0,l].T
    y = f['truth'][i,h,0,l]
    data = scores(pred,y,True)
    # A median swap is diagnostic. Preserve interval widths except for truncation at zero.
    centered = np.maximum(0,pred-pred[:,11:12]+f['submitted'][11,i,h,0,l,None])
    data['filed_center_wis'] = scores(centered,y,True).wis
    return [dict(**info,group=k,n=v.sum(),**data[v].mean().to_dict()) for k,v in take.items()]


def plot(f,original,smaller):
    ink,rust,teal = '#17334b','#ac4b1b','#007768'
    fig,axes = plt.subplots(2,3,figsize=(13.4,8.7),sharey='row')
    fig.subplots_adjust(left=.096,right=.972,top=.776,bottom=.265,wspace=.105,hspace=.34)
    fig.text(.055,.934,'COVID admissions    /    Forecasts from three November Wednesdays',
             fontsize=18,color=ink,weight='bold')
    fig.text(.055,.878,'All complete four-week windows in the fall comparison. November 11 had a one-week reporting delay.',
             color=ink,fontsize=11)
    lines = [Line2D([],[],color=ink,marker='o',lw=2.3),Line2D([],[],color=rust,ls='--',lw=2.5),
             Line2D([],[],color=teal,lw=2.6),Line2D([],[],color=teal,alpha=.3,lw=1.5)]
    fig.legend(lines,['Observed','Original training median','Smaller waves added in training, median',
                      '32 sampled paths with smaller waves'],ncol=4,loc='center',bbox_to_anchor=(.5,.83),
               frameon=False,fontsize=9.8)
    members = np.random.default_rng(968).choice(4096,128,replace=False)
    rows = []
    for col,i in enumerate([3,4,5]):
        days = f['dates'][i]
        issue = pd.Timestamp(days[0]-3)
        assert f['mask'][i,:,0].all() and (f['age'][i,0]==int(col==1)).all()
        for r,(code,title) in enumerate([('US','United States'),('CA','California')]):
            ax = axes[r,col]
            loc = list(f['locations']).index(code)
            y = f['truth'][i,:,0,loc]
            x = smaller[i,:,:,0,loc]
            a = original[i,:,:,0,loc]
            ax.plot(days,x[members[:32]].T,color=teal,lw=.95,alpha=.165)
            ax.plot(days,np.median(a,axis=0),color=rust,lw=2.3,ls='--')
            ax.plot(days,np.median(x,axis=0),color=teal,lw=2.6)
            ax.plot(days,y,color=ink,lw=2.5,marker='o',ms=5)
            ax.set_xticks(days,pd.DatetimeIndex(days).strftime('%b %-d'))
            ax.set_ylim(bottom=0)
            ax.grid(axis='y',color='#d9e5e8')
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=6,labelsize=9,labelcolor=ink)
            if r==0:
                ax.set_title(issue.strftime('%B %-d, %Y'),fontsize=12,color=ink,weight='bold',pad=12)
            if col==0:
                ax.set_ylabel(title,color=ink,weight='bold',labelpad=12)
            rows.append(pd.DataFrame(dict(location=code,issue=issue,member=np.repeat(members,4),
                week=np.tile(days,len(members)),observed=np.tile(y,len(members)),
                original=a[members].ravel(),smaller=x[members].ravel())))
    for row in axes:
        row[0].set_ylim(0,max(ax.dataLim.ymax for ax in row)*1.06)
    fig.text(.055,.182,
        'Both national GRUs learned revised admissions and ED shares for four recent and four future weeks from simulated preliminary reports in 2022–23 through\n'
        '2025–26. The second GRU saw admission histories at full, half or quarter size, with predictions returned to the original scale before scoring unchanged labels.\n'
        'Both used archived Wednesday inputs without filling gaps. Medians use 4,096 paths from eight fits at learning rate 0.0005. Each thin line follows one draw.\n'
        'California is the largest state by population. Outcomes available by December 16, 2026 were used in model selection.',
        fontsize=9.6,va='top',linespacing=1.45,color=ink)
    fig.savefig(OUT/'covid-fall-paths.png',dpi=165)
    pd.concat(rows).to_csv(OUT/'covid-fall-samples.csv',index=False)


def main():
    with np.load(benchmark('covid','archived')) as data:
        f = dict(data)
    rows = []
    for name in ('submitted','covid','half'):
        rows.extend(breakdown(f,f[name],rate='fixed',arm=name,seed='pool'))
    with np.load(ROOT/'archived-quantiles.npz') as z:
        for name in ('scaled_trees','scaled_quarter'):
            rows.extend(breakdown(f,z[name],rate='fixed',arm=name,seed='pool'))
    for rate in ['base','slow']:
        x = {arm:read(f,rate,arm) for arm in ['none','admissions']}
        for arm,samples in x.items():
            for seed,draws in zip(['pool',*range(576,584)],[samples,*np.split(samples,8,axis=1)],strict=True):
                rows.extend(breakdown(f,sampled_quantiles(draws),rate=rate,arm=arm,seed=seed))
        if rate=='base':
            plot(f,x['none'],x['admissions'])
    d = pd.DataFrame(rows)
    full = pd.read_csv(OUT/'rp16-covid-refit-weekly.csv')
    for row in d[(d.seed=='pool')&(d.group=='states')].itertuples():
        name = row.arm if row.rate=='fixed' else f'draws.growth.{row.rate}.paths.changes.{row.arm}'
        match = full[(full.model==name)&(full.inputs=='archived')&(full.target==f['targets'][0])&(full.group=='states')]
        np.testing.assert_allclose(row.wis,match.wis.item())
    d.to_csv(OUT/'covid-fall-breakdown.csv',index=False)


if __name__=='__main__':
    main()

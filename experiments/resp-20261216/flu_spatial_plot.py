"""How much does state dependence matter in the 128 retained flu trajectories?"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('data/experiments/rp16-blend')
OUT = Path('output/resp-20261216')


def rising(x):
    start = x[...,:2,:].mean(-2)
    return ((x[...,2:,:].mean(-2)-start)>=np.maximum(.10*start,5.)).sum(-1)


def main():
    fig,axes = plt.subplots(2,2,figsize=(11.6,8.4),sharey=True)
    fig.subplots_adjust(left=.09,right=.96,top=.80,bottom=.245,hspace=.48,wspace=.12)
    fig.text(.055,.937,'How many states will see flu admissions rise together?',fontsize=18,weight='bold')
    fig.text(.055,.894,'Black dots show observed counts across 50 states and DC. Shading shows the middle 90% of 128 sampled forecasts.',fontsize=10.5)
    fig.text(.055,.86,'A rise means weeks 2–3 average at least 10% and five admissions above weeks 0–1. Each point starts a four-week window.',fontsize=10)
    rows = []
    for row,season in enumerate(['2024-2025','2025-2026']):
        with np.load(ROOT/f'{season}-archived-base.weekly.change2/examples.npz') as f:
            assert f['locations'][-1]=='US' and len(f['locations'])==52
            ok = f['mask'][:,:,0,:-1].all((1,2))
            x = f['half_gaps'][ok,:,:,0,:-1]
            actual = rising(f['truth'][ok,:,0,:-1])
            days = pd.DatetimeIndex(f['dates'][ok,0])-pd.Timedelta(days=3)
        idx = np.random.default_rng(741).random((len(x),128,1,51)).argsort(1)
        shuffled = np.take_along_axis(x,idx,axis=1)
        for j,z in enumerate([x,shuffled]):
            v = rising(z)
            lo,mid,hi = np.quantile(v,[.05,.5,.95],axis=1)
            covered = (lo<=actual)&(actual<=hi)
            label = ['Intact draws','State paths paired at random'][j]
            rows.append(pd.DataFrame(dict(season=season,issue=days,model=label,lo=lo,median=mid,hi=hi,
                                          actual=actual,covered=covered)))
            ax = axes[row,j]
            color = ['#00796e','#ad521e'][j]
            ax.fill_between(days,lo,hi,color=color,alpha=.24,lw=0)
            ax.plot(days,mid,lw=1.4,color=color)
            ax.scatter(days,actual,color='#151e2c',s=12,zorder=4)
            ax.set_title(label,loc='left',fontsize=11,weight='bold',pad=8)
            ax.set_title(f'{covered.sum()} of {len(days)} covered',loc='right',color=color,fontsize=10,pad=8)
            ax.set_ylim(-2,53)
            ax.set_yticks(range(0,51,10))
            ax.grid(axis='y',alpha=.2)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5,labelsize=9)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            if not j:
                ax.set_ylabel(season.replace('-','–')+'   /   States rising',fontsize=10)
    fig.text(.055,.166,'Each panel uses the same 128 complete four-week paths per state. The right column randomly pairs paths across states once per issue.\nThe colored line shows the median. Forecasts use equal B7 and holiday network quantiles, switching to pooled change trees when either\nlatest report is missing. A holiday network with weekly noise and a loss on changes supplies the path ranks. Each fit used the three other\nseasons of 2022–23 through 2025–26 with simulated preliminary reports and revised admissions and ED labels. Evaluation uses archived\nWednesday inputs with gaps left missing. This illustration uses a subset of draws and overlapping forecast windows.',fontsize=9.3,va='top',linespacing=1.38)
    fig.savefig(OUT/'flu-spatial.png',dpi=170)
    d = pd.concat(rows)
    d.to_csv(OUT/'flu-spatial.csv',index=False)
    print(d.groupby(['model','season']).covered.agg(['sum','size','mean']))


if __name__=='__main__':
    main()

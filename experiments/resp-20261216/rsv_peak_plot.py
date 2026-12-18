"""Illustrate the two different RSV peaks. Realized dates select examples only."""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from fall import OUT
from seasons import PROBLEM

ROOT = Path('data/experiments/rp16-rsv-delays/trajectories')


def sample(season):
    parts = []
    for rate in ('base','slow'):
        for context in ('near','half'):
            name = f'{rate}.{context}.original'
            with np.load(ROOT/f'{name}-{season}-archived.npz') as f:
                if not parts:
                    data = {k:f[k] for k in ('truth','mask','locations','dates','age','targets','seeds','member')}
                for k,v in data.items():
                    np.testing.assert_array_equal(v,f[k])
                assert f['locations'][-1]=='US' and f['targets'][0]=='nhsn_rsv_admissions'
                parts.append(f['samples'][:,:,:,0,-1])
    return data,np.stack(parts,axis=1)


def plot():
    ink,teal = '#193550','#00796b'
    fig,axes = plt.subplots(2,2,figsize=(11.8,9.4),sharey=True)
    fig.subplots_adjust(left=.112,right=.965,top=.777,bottom=.261,wspace=.105,hspace=.30)
    fig.text(.055,.93,'RSV admissions    /    Two very different US peaks',weight='bold',fontsize=19,color=ink)
    fig.text(.055,.875,'Each forecast covers four weeks. The observed peak dates were used only to choose these examples.',
             color=ink,fontsize=11)
    fig.legend([Line2D([],[],color=ink,lw=2.4,marker='o'),Line2D([],[],color=teal,lw=2.5),
                Line2D([],[],color=teal,alpha=.35,lw=1.5)],
               ['Observed','Median of 512 sampled paths','32 individual paths'],
               loc='center',bbox_to_anchor=(.5,.83),ncol=3,frameon=False,fontsize=10)
    rows = []
    for j,s in enumerate(PROBLEM.folds):
        f,x = sample(s)
        valid = f['mask'][:,0,0,-1]
        peak = np.argmax(np.where(valid,f['truth'][:,0,0,-1],-np.inf))
        for r,i in enumerate((peak-2,peak+1)):
            ax = axes[r,j]
            dates = f['dates'][i]
            issue = pd.Timestamp(dates[0]-3)
            paths = x[i].reshape(-1,4)
            y = f['truth'][i,:,0,-1]
            assert f['mask'][i,:,0,-1].all() and f['age'][i,0,-1]==0
            ax.plot(dates,x[i,:,:8].reshape(-1,4).T,color=teal,lw=1,alpha=.19)
            ax.plot(dates,np.median(paths,axis=0),color=teal,lw=2.75)
            ax.plot(dates,y,color=ink,marker='o',lw=2.4,ms=5)
            ax.set_title(issue.strftime('Issued %B %-d, %Y'),fontsize=11.5,color=ink,weight='bold',pad=8)
            ax.set_xticks(dates,pd.DatetimeIndex(dates).strftime('%b %-d'))
            ax.spines[:].set_visible(False)
            ax.grid(axis='y',color='#e0ebee')
            ax.tick_params(length=0,pad=6,labelcolor=ink,labelsize=9)
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            if j==0:
                ax.set_ylabel('Before the peak' if not r else 'After the peak',color=ink,weight='bold',labelpad=10)
            for k,name in enumerate(['base.near','base.half','slow.near','slow.half']):
                rows.append(pd.DataFrame(dict(season=s,issue=issue,model=name,week=np.tile(dates,128),
                    member=np.repeat(f['member'],4),seed=np.repeat(f['seeds'][f['member']//512],4),
                    observed=np.tile(y,128),admissions=x[i,k].ravel())))
    axes[0,0].set_ylim(0,max(ax.dataLim.ymax for ax in axes.flat)*1.055)
    note = ('Each GRU learned revised admissions and ED shares for four recent and four future weeks from simulated preliminary histories. '
            'Training excluded the test season from 2022–23 through 2025–26. With admissions masked before November 2, 2024, the only admission '
            'training winter for each column was the other winter shown. The first column therefore uses later training data. '
            'Archived Wednesday reports retained their gaps. Each panel pools 128 complete paths from each combination of two learning rates '
            'and four-neighbor context alone or averaged with national context. Each combination used eight fits.')
    fig.text(.055,.181,textwrap.fill(note,139),va='top',color=ink,fontsize=9.5,linespacing=1.5)
    fig.savefig(OUT/'rsv-two-peaks.png',dpi=165)
    pd.concat(rows).to_csv(OUT/'rsv-two-peaks-samples.csv',index=False)


if __name__=='__main__':
    plot()

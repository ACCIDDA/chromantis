"""Show the same national flu draws before and after using pre-Christmas ED shares."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from christmas import saturday
from fall import OUT
from flu_forward import P
from flu_january import adjust, signals

ROOT = Path('data/experiments/rp16-flu-forward/paired/base.weekly.rare')


def plot():
    ink,rust,teal = '#1a3046','#ae4b1d','#007568'
    fig,axes = plt.subplots(2,2,figsize=(12.2,9.6),sharey=True)
    fig.subplots_adjust(left=.102,right=.96,top=.787,bottom=.287,wspace=.115,hspace=.27)
    fig.text(.055,.93,'Flu   /   Better January forecasts still missed the 2025 surge',
             color=ink,weight='bold',fontsize=18)
    fig.text(.055,.875,'US hospital admissions by week. Thin lines follow the same 32 sampled paths in each column.',
             color=ink,fontsize=11)
    fig.legend([Line2D([],[],color=color,lw=2.5,marker=marker) for color,marker in
               [(ink,'o'),(rust,None),(teal,None)]],['Observed','Original median','Adjusted median'],
               loc='center',bbox_to_anchor=(.5,.836),ncol=3,frameon=False,fontsize=10.5)
    rows = []
    summary = pd.read_csv(OUT/'flu-forward-check.csv').query(
        "arm=='rare' and correction=='corrected' and window=='preceding_two' and metric=='wis' and model=='full'")
    for j,s in enumerate(P.folds):
        with np.load(ROOT/f'january-{s}.npz') as data:
            f = dict(data)
        assert f['locations'][-1]=='US' and f['mask'].all()
        i = 2
        dates = f['dates'][i]
        assert dates[0]==saturday(s[:4])+14
        signal = signals(f,s)
        changed = adjust(f['unchanged'].swapaxes(0,1),f,s,signal,strength=1.,lag=1,smooth=True)
        np.testing.assert_allclose(f['full'],changed.swapaxes(0,1),rtol=1e-6)
        issue = pd.Timestamp(dates[0]-3)
        stats = summary[summary.season==s].set_index('target').loc[P.targets[0]]
        assert stats.n==1020
        for r,(model,color) in enumerate([('unchanged',rust),('full',teal)]):
            ax = axes[r,j]
            y = f['truth'][i,:,0,-1]
            paths = f[model][i,:,:,0,-1]
            assert paths.shape==(128,4)
            ax.plot(dates,paths[:32].T,color=color,alpha=.145,lw=1.)
            ax.plot(dates,np.median(paths,axis=0),color=color,lw=3)
            ax.plot(dates,y,color=ink,marker='o',lw=2.5,ms=5)
            ax.set_xticks(dates,pd.DatetimeIndex(dates).strftime('%b %-d'))
            ax.set_yticks(np.arange(0,60001,15000),['0','15k','30k','45k','60k'])
            ax.set_ylim(0,66000)
            assert paths[:32].max()<66000 and y.max()<66000
            ax.tick_params(length=0,pad=6,labelcolor=ink)
            ax.grid(axis='y',color='#dfebee')
            ax.spines[:].set_visible(False)
            if r==0:
                ax.set_title(issue.strftime('Forecast issued %B %-d, %Y'),color=ink,fontsize=12,weight='bold',pad=12)
            if j==0:
                ax.set_ylabel('Original paths' if r==0 else 'Adjusted paths',color=color,weight='bold',labelpad=12)
            rows.append(pd.DataFrame(dict(issue=issue,model=model,member=np.repeat(f['member'],4),
                week=np.tile(dates,len(paths)),admissions=paths.ravel(),observed=np.tile(y,len(paths)))))
        fig.text(.102+.454*j,.218,
            f'State/DC WIS    {stats.reference_score:.1f}  →  {stats.score:.1f}    ({stats.change_pct:.1f}%)',
            color=teal,weight='bold',fontsize=11.5)
    fig.text(.055,.176,
        'Lower WIS is better. Scores cover five archived Wednesdays starting Christmas week, all 50 states and DC and four forecast leads.\n'
        'The holiday network learned revised admissions and ED shares for the past and next four weeks from the preceding two seasons.\n'
        'Training simulated preliminary reports, added ED delays half the time and hid both reports in 8% of examples. ED reports issued before\n'
        'August 2024 were unavailable for simulation. The adjustment compares the latest available pre-Christmas ED share with 2023 and shifts\n'
        'later weeks of each path. Both winters informed the rule. Medians use 128 saved US draws at one rate. Scores use 4,096 draws per rate\n'
        'and average results over two learning rates.',
        fontsize=9.4,linespacing=1.5,color=ink,va='top')
    fig.savefig(OUT/'flu-forward-january.png',dpi=165)
    pd.concat(rows).to_csv(OUT/'flu-forward-january-samples.csv',index=False)


if __name__=='__main__':
    plot()

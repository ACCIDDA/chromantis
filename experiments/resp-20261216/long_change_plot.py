"""Evaluate long declines from the joint draws retained before the new training experiment."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analog_tail import ROOT, OUT, P
from refit import path_scores


def analyze():
    rows = []
    for season in P.folds:
        for rate in ('base','slow'):
            for arm in ('joint','weekly','block'):
                folder = ROOT/f'{season}-growth.{rate}.paths.changes.{arm}'
                with np.load(folder/'examples.npz') as saved:
                    fixed = dict(saved)
                x = fixed.pop('samples')
                assert x.shape[1:]==(128,12,2,52)
                fixed['mask'] &= fixed['age'][:,None,0,None,:]==0
                g = path_scores(x,fixed,dict(season=season,rate=rate,arm=arm))
                rows.append(g[g.location!='US'])
    d = pd.concat(rows)
    keys = ['season','target','ref','location']
    assert not d.duplicated(keys+['arm','rate']).any()
    assert d.groupby(keys).size().eq(6).all() and d.groupby(keys).drop_actual.nunique().eq(1).all()
    by = d.groupby(['season','target','ref','arm','rate'])
    summary = by.mean(numeric_only=True).assign(n=by.size()).reset_index()
    summary.to_csv(OUT/'covid-long-decline-pilot.csv',index=False)
    d['summer'] = d.ref.between('2025-08-01','2025-09-30')
    print(d.groupby(['season','summer','target','arm'])[
        ['drop_prob','drop_actual','drop_brier','long_change_wis','peak_week_rps']].mean().round(4).to_string())
    return summary


def plot(d):
    fig,axes = plt.subplots(1,2,figsize=(11.5,6.9))
    fig.subplots_adjust(left=.075,right=.965,bottom=.33,top=.755,wspace=.26)
    fig.text(.055,.91,'COVID   /   How many states will see a sustained decline?',fontsize=18,weight='bold')
    fig.text(.055,.85,'Share of states and DC where the average in weeks 9–12 falls at least 40% below the average in weeks 1–4',fontsize=11)
    summer = d[d.ref.between('2025-08-01','2025-09-30')]
    assert summer.n.eq(51).all()
    for ax,(target,g) in zip(axes,summer.groupby('target'),strict=True):
        table = g.groupby(['ref','arm']).drop_prob.mean().unstack()
        table['observed'] = g.groupby('ref').drop_actual.mean()
        days = table.index-pd.Timedelta(days=3)
        assert len(days)==8
        for k,label,col in [('observed','Observed','#1c2d3d'),('joint','Twelve-week model with peak loss','#a64719'),
                            ('block','Four-week model + historical continuation','#05756c')]:
            ax.plot(days,100*table[k],label=label,color=col,lw=2.5,marker='o',markersize=5)
        ax.set_xticks(days[::2],days[::2].strftime('%b %-d'))
        ax.set_title('Hospital admissions' if target==P.targets[0] else 'Share of ED visits',pad=12,weight='bold')
        ax.set_xlabel('Wednesday forecast date in 2025',labelpad=8)
        ax.set_ylim(-2,102)
        ax.set_yticks(range(0,101,20),[f'{v}%' for v in range(0,101,20)])
        ax.grid(axis='y',color='#dce2e8')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='center',bbox_to_anchor=(.5,.215),frameon=False,fontsize=10)
    fig.text(.055,.17,
        'Each decline also requires a drop of at least five admissions or 0.05 ED percentage points. Both national recurrent networks learned\n'
        'from simulated preliminary histories and revised admissions and ED in 2022–23 through 2024–25. One learned twelve weeks with\n'
        'four- and twelve-week peak losses. The other learned four weeks and extended each draw with eight weeks from one training episode.\n'
        'Archived Wednesday inputs retain reporting gaps. Each point averages 128 saved paths at each of two learning rates. These eight\n'
        'overlapping forecasts describe a single summer wave selected after evaluation.',va='top',fontsize=9.4,linespacing=1.35)
    fig.savefig(OUT/'covid-long-decline-pilot.png',dpi=160)


if __name__=='__main__':
    plot(analyze())

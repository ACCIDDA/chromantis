"""Compare archived current-report COVID forecasts with and without smaller training waves."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from covid_scale import ROOT, OUT, reference, rounded, trees
from issue_uncertainty import compare


def main():
    rows,tests = [],[]
    for season in ('2024-2025','2025-2026'):
        with np.load(reference('covid',season)) as x,np.load(ROOT/season/'archived-weekly.npz') as f:
            parent = f['parent']
            np.testing.assert_array_equal(parent,x['covid'])
            mask = x['mask'][:,:,0] & (x['locations']!='US') & (x['age'][:,None,0]==0)
            dates = pd.DatetimeIndex(x['dates'][:,0])
            i,h,l = np.nonzero(mask)
            truth = x['truth'][:,:,0][mask]
            smaller = f['regular-adjusted-smaller-adjusted']
            original = f['regular-adjusted-original-adjusted']
            for name,q in dict(parent=parent,scaled=smaller,original=original,half=f['half'],
                               blend=rounded((smaller+parent)/2),unscaled_blend=rounded((original+parent)/2)).items():
                pred = q[:,:,:,0][:,mask].T
                scores = trees.scores(pred,truth,True)
                rows.append(scores.assign(season=season,ref=dates[i],h=h,model=name,truth=truth,forecast=pred[:,11]))
        d = pd.concat(rows).query('season==@season')
        by = d.groupby(['ref','model'])
        ix = pd.MultiIndex.from_product([dates,d.model.unique()],names=['ref','model'])
        full = by.mean(numeric_only=True).assign(n=by.size()).reindex(ix,fill_value=0).reset_index()
        pairs = [('blend','parent'),('blend','half'),('blend','unscaled_blend'),('scaled','original')]
        for metric in ['wis','logwis']:
            tests.extend(compare(full,pairs,metric,season=season))
    pd.DataFrame(tests).to_csv(OUT/'covid-scale-blend-sensitivity.csv',index=False)
    d = pd.concat(rows)
    by = d.groupby(['season','model','ref','h'])
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'covid-scale-blend-issues.csv')
    fig,axes = plt.subplots(1,2,figsize=(11,6.5),gridspec_kw={'width_ratios':[1.4,1]})
    fig.subplots_adjust(left=.07,right=.97,bottom=.30,top=.74,wspace=.30)
    fig.text(.06,.91,'COVID admissions   /   Learning from smaller waves',fontsize=18,weight='bold')
    fig.text(.06,.852,'Archived Wednesday reports with current admissions across all 50 states and DC',fontsize=11)
    ax = axes[0]
    cur = d[(d.ref>='2026-04-04')&(d.h==0)]
    series = cur.groupby(['model','ref']).forecast.mean().unstack('model')
    series['observed'] = cur.groupby('ref').truth.mean()
    colors = dict(observed='#1d2837',original='#ba5318',scaled='#027d74',blend='#6d50a6',parent='#48709c')
    for name,label in [('original','Original training waves'),('scaled','With smaller waves'),('observed','Revised observations')]:
        ax.plot(series.index,series[name],lw=2.2,color=colors[name],marker='.' if name=='observed' else None,label=label)
    ax.set_xticks(series.index[::4],series.index[::4].strftime('%b %-d'))
    ax.legend(frameon=False,fontsize=9.5,loc='upper left')
    ax.set_title('Current-week tree forecasts, April–August 2026',fontsize=11,weight='bold',pad=13)
    ax.set_ylabel('Mean of state medians and observed counts')
    ax = axes[1]
    data = d.groupby(['season','model']).wis.mean().unstack('model')
    for j,(name,label) in enumerate([('parent','Six neural models'),('blend','Equal blend with scaled trees')]):
        pos = np.arange(2)+(j-.5)*.34
        bars = ax.bar(pos,data[name],width=.32,color=colors[name],label=label)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10)
    ax.set_xticks([0,1],['2024–25','2025–26'])
    ax.set_ylim(0,35)
    ax.legend(frameon=False,fontsize=9.5,loc='upper right')
    ax.set_title('All four horizons, lower WIS is better',fontsize=11,weight='bold',pad=13)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e3e8ec')
        ax.set_ylim(bottom=0)
        ax.tick_params(length=0,pad=6)
    fig.text(.06,.20,
        'For each test season, training used the other three seasons of 2022–23 through 2025–26. The pooled trees learned\n'
        'changes from simulated preliminary histories adjusted for recent revisions. Additional copies scaled admission histories and revised\n'
        'admission labels to half and quarter size, leaving ED unchanged. Five neural models used simulated histories and one used revised\n'
        'histories. All learned from revised admissions and ED shares. The smaller-wave blend was chosen after inspecting these seasons.\n'
        'The left panel shows a selected low period. The right panel includes 6,834 and 8,874 state and DC forecasts, respectively.',
        fontsize=9.5,va='top',linespacing=1.45)
    fig.savefig(OUT/'covid-scaled-waves.png',dpi=160)


if __name__=='__main__':
    main()

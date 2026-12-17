"""Compare two ways of linking identical weekly RSV quantiles into four-week trajectories."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

OUT = Path('output/resp-20261216')


def main():
    d = pd.read_csv(OUT/'rp16-rsv-paths-rises-uncertainty.csv')
    d = d[(d.inputs=='archived') & (d.model=='changes') & (d.baseline=='usual')]
    d = d[(d.group=='all') | (d.metric=='direction_rps')]
    measures = {'direction_rps':'After a rise','peak_week_rps':'Peak week',
                'large_brier':'Large reversal','peak_wis':'Peak size'}
    fig,axes = plt.subplots(1,2,figsize=(12,7.5))
    fig.subplots_adjust(left=.15,right=.965,bottom=.31,top=.79,wspace=.13)
    fig.text(.047,.936,'RSV  /  Better timing at the same weekly forecast',fontsize=18,weight='bold')
    fig.text(.047,.883,'Change in score after adding weekly noise and training on signed changes. Left of zero is better.',fontsize=11)
    colors = ['#05786F','#A04B16']
    for i,(target,label) in enumerate([('nhsn_rsv_admissions','Admissions'),('nssp_rsv_proportion','ED share')]):
        ax = axes[i]
        ax.axvline(0,color='#545965',lw=1.1)
        for j,key in enumerate(measures):
            for s,season in enumerate(['2024-2025','2025-2026']):
                for r,rate in enumerate(['base','slow']):
                    sub = d[(d.target==target)&(d.metric==key)&(d.season==season)&(d.rate==rate)]
                    assert len(sub)==1
                    stat = sub.iloc[0]
                    y = 3-j+.15-.20*s-.10*r
                    ax.plot([stat.block_p05,stat.block_p95],[y,y],color=colors[s],lw=1.25)
                    ax.scatter(stat.change_pct,y,s=32,edgecolor=colors[s],facecolor='white' if r else colors[s],zorder=4)
            if j<3:
                ax.axhline(2.5-j,color='#e6e7ea',lw=1)
        ax.set(xlim=(-35,21),ylim=(-.42,3.42))
        ax.set_xticks([-30,-20,-10,0,10,20])
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.set_yticks([3,2,1,0],list(measures.values()) if not i else [])
        ax.set_title(label,fontsize=13,weight='bold',pad=12)
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.spines[:].set_visible(False)
    for k,label in enumerate(['2024–25','2025–26']):
        fig.text(.05+.10*k,.225,label,color=colors[k],weight='bold',fontsize=10)
    fig.text(.26,.225,'Filled dots use learning rate 0.0005, open dots 0.00025. Lines span the middle 90% of four-week block resamples.',fontsize=9.2)
    fig.text(.05,.18,
        'After a reported rise, we score the probabilities of falling, slowing or continuing as fast in weeks 2–3 versus 0–1. Direction and peak week use ranked\n'
        'probability scores, a large reversal uses the Brier score and peak size uses weighted interval score. Other rows include all complete four-week windows.\n'
        'Both neighbor GRUs learned from simulated preliminary reports and revised RSV admissions and ED labels in the other three seasons of 2022–23 through\n'
        '2025–26. Admissions before November 2024 were masked. Each replay used archived Wednesday reports with gaps left missing. Both sets of 4,096 paths\n'
        'match the same weekly quantiles from the four-model and neighbor GRU blend for admissions and the neighbor GRU alone for ED.',va='top',fontsize=9,linespacing=1.4)
    fig.savefig(OUT/'rsv-direction.png',dpi=170)


if __name__=='__main__':
    main()

"""Paired test of delayed flu ED reporting on the same held-out 2025–26 forecasts."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path('output/resp-20261216')
d = pd.read_csv(OUT/'flu-ed-mask.csv')
fig,axes = plt.subplots(2,2,figsize=(11.5,8.5),sharex=True,sharey='row')
fig.subplots_adjust(left=.105,right=.967,top=.77,bottom=.245,wspace=.09,hspace=.19)
fig.text(.055,.935,'Flu ED share  /  How much does one missing report cost?',weight='bold',fontsize=17)
fig.text(.055,.886,'The same 8,106 state and DC forecasts in 2025–26, with the latest week of ED reports visible or hidden.',fontsize=11)
styles = [('half','Neural blend','#637286'),('mix','Add trees','#b2501d'),
          ('trained_delay','Add trees trained with delays','#007567')]
for j,(k,label,color) in enumerate(styles):
    fig.text([.055,.248,.398][j],.835,label,color=color,weight='bold',fontsize=10.3)
    for col,(view,title) in enumerate([('archived','Latest ED reports visible'),('withheld','Latest ED reports hidden')]):
        g = d[(d.model==k)&(d.inputs==view)&d.group.str.startswith('h')].sort_values('group')
        assert list(g.group)==['h0','h1','h2','h3']
        for row,y in enumerate([g.wis,100*g.c90]):
            ax = axes[row,col]
            ax.plot(range(4),y,color=color,lw=2.1,marker=['o','s','^'][j],ms=5.6,
                    linestyle='--' if j==1 else '-',markerfacecolor='white' if j==1 else color)
for col,title in enumerate(['Latest ED reports visible','Latest ED reports hidden']):
    axes[0,col].set_title(title,fontsize=12,weight='bold',pad=11)
    axes[1,col].axhline(90,lw=1.1,ls=':',color='#283747')
    for row in range(2):
        ax = axes[row,col]
        ax.set_xticks(range(4),['Current week','+1 week','+2 weeks','+3 weeks'])
        ax.set_ylim(*([.15,.75] if row==0 else [70,95]))
        ax.set_xlim(-.25,3.25)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.tick_params(length=0,pad=6,labelsize=9)
axes[0,0].set_ylabel('Weighted interval score\n(percentage points, lower is better)',fontsize=10)
axes[1,0].set_ylabel('90% interval coverage (%)',fontsize=10)
fig.text(.055,.167,
    'The neural blend gives equal weight to B7 and the exact-date holiday network. Each tree blend averages neural quantiles with pooled boosted\n'
    'tree quantiles. All trained on simulated preliminary reports from 2022–23 through 2024–25 and revised flu admissions and ED labels. Only the\n'
    'green series uses trees retrained with the newest ED week hidden in half of training episodes. Each fitted model was replayed on archived\n'
    'Wednesday reports, then replayed with just the newest ED week withheld nationwide. The dotted line marks nominal coverage.\n'
    'All comparisons retain complete four-week draws from the holiday network trained on changes, mapped to the indicated weekly quantiles.',
    fontsize=9.2,va='top',linespacing=1.43)
fig.savefig(OUT/'flu-ed-mask.png',dpi=170)

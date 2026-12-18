"""Compare the same eight trajectory settings on current reports and one interruption."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUT = Path('output/resp-20261216')
d = pd.read_csv(OUT/'rp16-rsv-context-paired.csv').query(
    "inputs=='archived' and kind=='mixture' and target=='nhsn_rsv_admissions'").copy()
d[['rate','summary','decoder','context']] = d.name.str.split('.',expand=True)
d = d.query("context!='unmasked' and decoder=='changes'")
rows = [(c,r) for c in ('near','half','adaptive','us') for r in ('base','slow')]
labels = ['Four neighbors','Equal mix with US','Learned mix with US','US alone']
colors = ['#00796c','#b24620']
fig,axes = plt.subplots(1,3,figsize=(12,6.8))
fig.subplots_adjust(left=.235,right=.973,top=.746,bottom=.276,wspace=.19)
fig.text(.025,.932,'RSV admissions during a seven-week reporting gap',fontsize=19,weight='bold')
fig.text(.025,.878,'Each line pairs eight-seed forecasts that differ only in whether the GRU learns a season summary.',
         fontsize=11)
fig.legend([Line2D([],[],marker=m,ls='',color=c,ms=8) for c,m in zip(colors,'o^')],
           ['Without season summary','With season summary'],frameon=False,ncol=2,
           loc='upper left',bbox_to_anchor=(.012,.86))
for i,(ax,season,group) in enumerate(zip(axes,['2024-2025','2025-2026','2025-2026'],
                                        ['current_admissions','current_admissions','stale'])):
    g = d[(d.group==group)&(d.season==season)]
    assert len(g)==16 and g.n.nunique()==1
    x = g.pivot(index=['context','rate'],columns='summary',values='wis').loc[rows,['code0','code4']]
    for j,(a,b) in enumerate(x.values):
        ax.plot([a,b],[j,j],color='#839298',lw=1.7)
        for value,c,m in zip((a,b),colors,'o^'):
            ax.plot(value,j,marker=m,ls='',color=c,ms=7)
    if i==2:
        ax.set_xscale('log')
        ax.set_xticks([10,30,100,300,1000],['10','30','100','300','1,000'])
        ax.set_xlim(5,1250)
        ax.minorticks_off()
    elif i==0:
        ax.set_xlim(12.7,16.7)
    else:
        ax.set_xlim(8.7,11.5)
    for y in (1.5,3.5,5.5):
        ax.axhline(y,lw=.75,c='#d9e0e5')
    ax.set_ylim(7.55,-.55)
    ax.set_yticks(range(8),[f'{label}    {lr}' for label in labels for lr in ('0.0005','0.00025')] if i==0 else [])
    ax.tick_params(length=0,labelsize=9,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#e3eaed',lw=.7)
    ax.set_axisbelow(True)
    ax.set_title(['2024–25   Current','2025–26   Current','2025–26   Delayed'][i]+
                 f'   ·   {g.n.iloc[0]:,}',fontsize=10,weight='bold',pad=9)
    ax.set_xlabel('Admission WIS'+('  (log axis)' if i==2 else ''),fontsize=10,labelpad=7)
fig.text(.025,.162,'Lower WIS is better. Panels count state/DC forecasts across horizons 0–3. Rows give context and learning rate.',fontsize=10)
fig.text(.025,.112,'Fit on three seasons of 2022–26, holding out the season shown. Simulated preliminary reports included national gaps in 25% of\ntraining episodes. Models learned revised admissions and ED shares for four recent and four future weeks, with weekly variation\nand a loss on signed changes. Archived Wednesday reports kept gaps, including October 4–November 15, 2025 reference dates.',
         va='top',fontsize=9,linespacing=1.5)
fig.savefig(OUT/'rsv-reporting-gap.png',dpi=160)

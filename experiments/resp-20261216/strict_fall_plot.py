"""How much does one reporting gap affect the matched fall admissions comparison?"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path('output/resp-20261216')
data = pd.read_csv(OUT/'strict-fall.csv')
old = pd.read_csv(OUT/'fall-scores.csv').query("group=='states' and fall==2026 and hub!='flusight'")
old = old[old.model.isin(['w0-0','w1-1','w0.5-0.5','submitted'])].copy()
old['model'] = [{'w0-0':h,'w1-1':'national' if h=='covid' else 'neighbors','w0.5-0.5':'half','submitted':'submitted'}[k]
                for h,k in zip(old.hub,old.model)]
check = data.query("period=='all' and inputs=='as_replayed'").merge(old,on=['hub','target','model'],validate='1:1')
assert len(check)==16
for k in ['n','wis','logwis']:
    np.testing.assert_allclose(check[k+'_x'],check[k+'_y'])
morning = pd.read_csv(OUT/'thursday-fall.csv')
pd.testing.assert_frame_equal(data.query("inputs=='as_replayed'"),morning.query("inputs=='as_replayed'"))
data = pd.concat([data.query("inputs=='archived'"),morning.query("inputs=='thursday'")])
audit = pd.read_csv(OUT/'holiday-audit.csv')
assert audit.filled.sum()==audit.matches.sum()==232 and audit.latest_differences.sum()==0

fig,axes = plt.subplots(1,2,figsize=(12,6.7))
fig.subplots_adjust(left=.17,right=.97,bottom=.38,top=.75,wspace=.58)
fig.text(.04,.91,'How the November 12 reports change the fall admissions ranking',weight='bold',fontsize=17)
fig.text(.04,.85,'State and DC weighted interval score (WIS) across horizons 0–3. Lower is better. Each pair uses the same models and outcomes.',fontsize=10)
for ax,(hub,net,title,labels) in zip(axes,[
        ('covid','national','COVID-19    ·    Nov 4 – Dec 9    ·    918 tasks',['Six-model mixture','National GRU']),
        ('rsv','neighbors','RSV    ·    Oct 14 – Dec 9    ·    1,530 tasks',['Four-model mixture','Neighbor GRU'])]):
    d = data[(data.target==f'wk inc {hub} hosp')&(data.period=='all')]
    table = d.pivot(index='model',columns='inputs',values='wis').loc[[hub,'half',net,'submitted']]
    ax.set_title(title,fontsize=11,pad=13,weight='bold')
    for y,(name,row) in enumerate(table.iterrows()):
        a,b = row.thursday,row.archived
        single = name=='submitted'
        ax.plot([a,b],[y,y],color='#b2bbc5',linewidth=3,zorder=1)
        ax.scatter(a,y,color='#526b80',s=75,zorder=2)
        if not single:
            ax.scatter(b,y,color='#bb4d24',s=75,zorder=2)
            ax.text(a,y-.16,f'{a:.2f}',ha='center',va='bottom',fontsize=9,color='#344c62')
        ax.text(b,y+.15,f'{b:.2f}',ha='center',va='top',fontsize=9,color='#344c62' if single else '#a33b19')
    ax.set_ylim(3.62,-.62)
    ax.set_yticks(range(4),[labels[0],'Equal blend',labels[1],'Filed'])
    ax.margins(x=.13)
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',alpha=.16)
fig.text(.045,.292,'●  Thursday, Nov 12 at 11 am Eastern',fontsize=10,weight='bold',color='#526b80')
fig.text(.36,.292,'●  Wednesday, Nov 11 at 11 pm Eastern',fontsize=10,weight='bold',color='#bb4d24')
fig.text(.045,.237,'Only the Nov 11 issue changes. Both Hubs published admissions and ED reports on Thursday morning and accepted the filings that afternoon.\n'
         'The Thursday replay uses the complete Hub histories available that morning. The Wednesday replay omits unavailable reports. Other inputs\n'
         'and filings stay fixed. Excluding this issue, the six-model COVID-19 mixture and equal RSV blend lead the fixed alternatives. Outcomes run through Dec 12.\n\n'
         'Models trained on 2022–23 through 2025–26 using simulated preliminary histories, except for one COVID-19 model using revised histories.\n'
         'Labels were revised admissions and ED shares. The recurrent networks (GRUs) also reconstructed four recent weeks. Equal blends average\n'
         'the mixture and GRU quantiles. This comparison is retrospective.',fontsize=9,va='top',linespacing=1.38)
fig.savefig(OUT/'holiday-timing.png',dpi=160)

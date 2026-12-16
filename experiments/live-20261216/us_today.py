"""December 16 national drafts, showing the reported week and the four forecast weeks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from score import ROOT

folder=ROOT/'comparison'
panels=[
    ('flusight','Flu',19727,3.35,[('equal','50/50'),('b7','Earlier B7'),('holidays','Holiday'),('flusight','No calendar')]),
    ('covid','COVID-19',8921,1.00,[('covid','Six-model ensemble'),('national','National GRU')]),
    ('rsv','RSV',3183,.26,[('rsv','Four-model ensemble'),('neighbors','Neighbor GRU')])]
ink='#193248'
colors=['#007567','#4667a4','#c25923','#916195']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#cbd2df','axes.axisbelow':True})
fig,axes=plt.subplots(2,3,figsize=(15.8,9.1))
fig.subplots_adjust(left=.06,bottom=.24,top=.785,right=.977,hspace=.52,wspace=.24)
fig.text(.036,.935,'US respiratory forecasts    /    December 19 to January 9',fontsize=22,weight='bold')
fig.text(.036,.887,'Drafts prepared December 16, 2026. Black dots show December 12 reports. Lines show medians. Green marks the recommended draft with its 90% interval.',fontsize=11)
rows=[]
for col,(hub,name,admit,share,models) in enumerate(panels):
    d=pd.read_csv(folder/f'{hub}-intervals.csv',dtype={'location':str})
    d=d[(d.location=='US') & d.horizon.notna()].copy()
    d['week_ending']=(pd.Timestamp('2026-12-19')+pd.to_timedelta(d.horizon*7,unit='D')).dt.strftime('%Y-%m-%d')
    rows.append(d)
    for row,(measure,last,unit) in enumerate([('hosp',admit,'admissions'),('visits',share,'share of ED visits (%)')]):
        ax=axes[row,col]
        ax.set_title(name+'   /   '+unit,fontsize=13,weight='bold',loc='left',pad=10)
        ax.grid(axis='y',color='#dfe7ed')
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.set_xticks(range(5),['Dec 12','Dec 19','Dec 26','Jan 2','Jan 9'])
        ax.scatter([0],[last],color=ink,zorder=6,s=32)
        ax.yaxis.set_major_formatter('{x:,.0f}' if row==0 else '{x:.2f}')
        x=np.arange(1,5)
        for j,(key,label) in enumerate(models):
            v=d[(d.model==key)&d.target.str.endswith(measure)].sort_values('horizon')
            assert list(v.horizon)==[0,1,2,3]
            q=v[['p05','median','p95']]*(1 if row==0 else 100)
            if j==0:
                ax.fill_between(x,q.p05,q.p95,color=colors[j],alpha=.14)
            ax.plot(x,q['median'],color=colors[j],lw=2.6 if j==0 else 1.85,
                    marker='o',ms=4,label=label,ls=['-','--','-.',':'][j],zorder=5-j)
        if row==0:
            ax.legend(frameon=False,ncol=len(models),loc='lower center',bbox_to_anchor=(.5,1.14),
                      handlelength=1.5,handletextpad=.45,columnspacing=.85,fontsize=9)
        ax.set_ylim(bottom=max(0,ax.get_ylim()[0]))
        ax.set_xlim(-.18,4.2)
notes=[
'All weekly networks used 2022–23 through 2025–26 data with simulated reporting errors to learn future admissions and ED shares. RSV admission labels begin November 2024.',
'The holiday model and new recurrent networks also learned revised recent weeks. Each uses 16 saved fits. The forecasts use updated December 16 inputs with no retraining.',
'Flu 50/50 averages B7 and holiday quantiles. B7 uses Kinsa and includes an ILI-pretrained model. No calendar is the model used before last week’s manual edits.',
'The COVID-19 challenger reads national trends. The RSV challenger uses neighboring states and season summaries. The recommended ensembles retain the existing model mixtures.',
'US forecasts are estimated separately. ED percentages are shown here, while the accompanying CSV contains proportions. The December 12 reports may be revised.']
for i,note in enumerate(notes):
    fig.text(.036,.161-.029*i,note,fontsize=9.6)
fig.savefig(folder/'US-drafts.png',dpi=140)
fig.savefig(folder/'US-drafts.pdf')
pd.concat(rows,ignore_index=True).to_csv(folder/'US-drafts.csv',index=False)

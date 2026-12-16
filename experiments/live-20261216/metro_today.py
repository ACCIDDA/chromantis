"""Display a few short-range MetroCast forecasts and tabulate every draft."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from metro import ROOT

obs = pd.read_csv(ROOT/'source/latest-data.csv',parse_dates=['target_end_date']).dropna()
names = pd.read_csv(ROOT/'source/locations.csv').set_index('location').location_name
cols = ['target','location','target_end_date']
tables = {}
for n in [50,75,100]:
    d = pd.read_parquet(ROOT/f'draft-{n}/2026-12-19-ACCIDDA-Chromantis.parquet')
    assert np.isfinite(d.value).all() and d.notna().all().all()
    d.target_end_date = pd.to_datetime(d.target_end_date)
    q = d.groupby(cols).value.quantile([.05,.5,.95]).unstack()
    q.columns = ['p05','median','p95']
    tables[n] = q
    ca = q.loc['Flu hosp admits']
    pd.testing.assert_frame_equal(ca,tables[50].loc['Flu hosp admits'])
out = pd.concat(tables,names=['four_week_ED_percent']).reset_index()
out['location_name'] = out.location.map(names)
out.to_csv(ROOT/'metro-intervals.csv',index=False,float_format='%.5f')
p = out[(out.target=='Flu ED visits pct') & (out.target_end_date<='2027-01-09')].pivot(
    index=['target_end_date','location'],columns='four_week_ED_percent',values='median')
print((p[100]-p[50]).groupby(level=0).agg(['median','min','max',lambda v: (v<0).sum()]))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'font.size':10,'axes.axisbelow':True,'text.color':'#1c3046','axes.edgecolor':'#bac6d2'})
fig,axs = plt.subplots(2,3,figsize=(14,8.3))
fig.subplots_adjust(left=.057,right=.98,top=.79,bottom=.195,wspace=.23,hspace=.47)
fig.text(.043,.928,'MetroCast    /    How quickly does flu activity turn?',fontsize=21,weight='bold')
fig.text(.043,.878,'December 19, 2026 reference   •   Flu share of ED visits (%) in five locations and California flu hospital admissions (count)   •   Drafts prepared December 16',fontsize=11)
for ax,loc in zip(axs.flat,['north-carolina','rtp-area','houston','minneapolis','nyc','california']):
    ca = loc=='california'
    y = obs[(obs.location==loc)&(obs.target_end_date>='2026-10-31')].sort_values('target_end_date')
    ax.plot(y.target_end_date,y.observation,color='#253343',lw=2,marker='o',ms=4,label='Reported')
    for n,c,style in [(50,'#2560aa','--'),(75,'#cd6122','-.'),(100,'#007666','-')]:
        if ca and n!=100:
            continue
        q = tables[n].xs(loc,level='location').droplevel('target').loc[:'2027-01-09']
        if n==100:
            ax.fill_between(q.index,q.p05,q.p95,color=c,alpha=.14,label='90% range for green line')
        ax.plot(q.index,q['median'],color=c,lw=2.25,ls=style,marker='o',ms=4,label=f'{n}% four-week')
    ax.set_title(names.loc[loc]+('  •  admissions' if ca else '  •  ED %'),loc='left',weight='bold',fontsize=11)
    ax.grid(axis='y',color='#e3e9ef')
    ax.set_ylim(bottom=0)
    ax.set_xticks(pd.to_datetime(['2026-10-31','2026-11-21','2026-12-12','2026-12-26','2027-01-09']))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.tick_params(length=0,pad=6,labelsize=9)
handles,labels=axs.flat[0].get_legend_handles_labels()
order=[0,1,2,4,3]
fig.legend([handles[k] for k in order],[labels[k] for k in order],loc='upper left',bbox_to_anchor=(.036,.862),frameon=False,ncol=5)
notes=[
'ED lines show medians. Both networks learned future local flu ED percentages from revised 2022–23 to 2025–26 histories with state inputs. The second network predicts the full season.',
'Weights give the four-week model’s share of 100 paths through Jan 9. The full-season model supplies the rest and all later weeks. NYC reports stop Dec 5. The other ED panels reach Dec 12.',
'All three California drafts agree. Nine models learned admissions from Oct 2022 to July 2026. Each uses Dec 5 CDPH admissions scaled by the statewide NHSN change to Dec 12.',
'All models used saved fits with updated inputs. Bands show the 5th–95th percentiles across 100 paths. California includes an estimate for Dec 12.']
for i,note in enumerate(notes):
    fig.text(.043,.117-.028*i,note,fontsize=9)
fig.savefig(ROOT/'metro-today.pdf')
fig.savefig(ROOT/'metro-today.png',dpi=145)

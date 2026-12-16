"""Three selected US forecasts and score tables for every archived round."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd
from archive import OUT, FLU, ED, DATES, LABELS, NAMES

navy, grey, teal = '#162e44', '#50687b', '#007766'
colors = ['#496993','#ac541d',teal,'#7652a1']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy, 'axes.labelcolor':grey,
                     'xtick.color':grey,'ytick.color':grey,'pdf.fonttype':42})
f = pd.read_csv(OUT/'flu-forecasts.csv',dtype={'location':str})
s = pd.read_csv(OUT/'all-issues.csv')
national=f[f.location=='US']
a=s[(s.hub=='FluSight') & (s.area=='states')]
dates=['2026-10-07','2026-11-04','2026-12-09']
models=NAMES[:4]
titles=['Initial run','Submitted','New holiday model','50/50 blend']
subtitles=['Before any changes','Final filed quantiles','16 fits, actual calendar','New model + earlier B7']
def label(fig,x,y,text,size=10,color=navy,bold=False,align='left'):
    return fig.text(x,y,text,fontsize=size,color=color,fontweight='bold' if bold else 'normal',ha=align,va='center')
def box(fig,x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,ec='none',zorder=-2))
def page(title,n,subtitle):
    fig=plt.figure(figsize=(13.5,9.5))
    label(fig,.044,.959,'CHROMANTIS    /    FORECAST ARCHIVE                                     OCT – DEC  2026',9,teal,True)
    label(fig,.954,.959,f'{n:02d}    /    04',9,grey,True,'right')
    label(fig,.042,.912,title,21,navy,True)
    label(fig,.044,.868,subtitle,10.5,grey)
    box(fig,.044,.843,.91,.0015,'#ccdae1')
    return fig

def paths(target,n):
    hosp=target==FLU
    unit=1 if hosp else 100
    title='US flu admissions' if hosp else 'Flu share of US emergency visits'
    fig=page(title,n,'Colored lines show forecast medians. Shading covers the middle 90%. Black diamonds show reports available by December 16. Dates under each plot are week endings.')
    for col in range(4):
        center=.239+.204*col
        label(fig,center,.808,titles[col],12,colors[col],True,'center')
        label(fig,center,.783,subtitles[col],9,grey,False,'center')
    for row,day in enumerate(dates):
        u=national[(national.target==target)&(national.issued==day)&national.model.isin(models)]
        assert len(u)==16
        low=min(u.q05.min(),u.observation.min())*unit
        high=max(u.q95.max(),u.observation.max())*unit
        base=.594-.221*row
        label(fig,.044,base+.105,pd.Timestamp(day).strftime('%b %d'),12,navy,True)
        label(fig,.044,base+.08,'Issued',8.5,grey)
        label(fig,.044,base+.037,f'{u.observation.notna().sum()//4} of 4',9,teal,True)
        label(fig,.044,base+.018,'observed',8.5,grey)
        for col,key in enumerate(models):
            t=u[u.model==key].sort_values('target_end_date')
            x=np.arange(4)
            ax=fig.add_axes([.151+.204*col,base,.176,.149])
            ax.set_facecolor('#f7f9fb')
            ax.set_xlim(-.24,3.24)
            ax.set_ylim(max(0,low-.1*(high-low)), high+.1*(high-low))
            ax.fill_between(x,t.q05.to_numpy()*unit,t.q95.to_numpy()*unit,color=colors[col],alpha=.15,lw=0)
            ax.plot(x,t['median'].to_numpy()*unit,color=colors[col],lw=2.1,marker='o',ms=4)
            ax.plot(x,t.observation.to_numpy()*unit,color='#142332',marker='D',mec='white',mew=.6,ms=5,lw=1.4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4,prune='both'))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v/1000:g}k' if hosp else f'{v:g}%'))
            ax.set_xticks(x,pd.to_datetime(t.target_end_date).dt.strftime('%b %d'),fontsize=7.9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#dce4e9',lw=.6)
            ax.tick_params(length=0,labelleft=col==0,labelsize=8,pad=4)
    label(fig,.044,.081,'The three issue dates each had a change before final filing. The same vertical scale applies across each row. Future outcomes are left blank.',9,grey)
    label(fig,.044,.055,'Replays use the same Wednesday reports as the original runs. The 50/50 blend averages matching quantiles and was proposed after seeing the December 12 report.',9,grey)
    return fig

def scorepage():
    fig=page('All ten flu rounds   /   50 states and DC',3,'Weighted interval score (WIS) over 23 quantiles. Lower is better. Shading marks the lowest score in each group. Dates are Wednesdays in 2026.')
    xs=[.045,.133,.315,.39,.46,.53,.60,.683,.757,.828,.902]
    def write(y,items,bold=False,best=None,size=9.2):
        for j,(x,item) in enumerate(zip(xs,items)):
            c=teal if best and j in best else navy
            if best and j in best: box(fig,x-.027,y-.014,.055,.028,'#d9f2eb')
            label(fig,x,y,item,size,c,bold or c==teal,'left' if j<2 else 'center')
    label(fig,.495,.806,'ADMISSIONS    /    COUNTS',9,teal,True,'center')
    label(fig,.790,.806,'ED SHARE    /    PERCENTAGE POINTS',9,teal,True,'center')
    write(.769,['Issued','Filing history','Weeks¹']+models*2,True,size=8.7)
    grouped=a[a.model.isin(models)].pivot(index='issued',columns=['target','model'],values='wis')
    for i,(issue,z) in enumerate(grouped.sort_index().iterrows()):
        total=issue=='All'
        if total: assert i==10
        y=.728-i*.041
        if i%2==0:box(fig,.04,y-.019,.917,.038,'#eff4f7' if not total else '#dce9ef')
        weeks='34' if total else str(min(4,10-i))
        vals=['Pooled','All observed tasks',weeks] if total else [DATES[i],LABELS[i],weeks]
        best=[]
        for key,fmt in [(FLU,'.2f'),(ED,'.3f')]:
            data=z[key][models]
            best.extend(len(vals)+j for j,v in enumerate(data) if abs(v-data.min())<1e-9)
            vals.extend(format(v,fmt) for v in data)
        write(y,vals,total,best)
    label(fig,.044,.259,'¹ Observed target weeks out of four per issue. The pooled row gives each available location, week and horizon equal weight. Repeated target weeks share outcomes.',9,grey)
    label(fig,.044,.218,'What changed before filing',11,navy,True)
    label(fig,.044,.188,'Oct 7 switched from eight models to B7. Nov 4 halved the reporting correction. Nov 25 and Dec 9 used other teams’ forecasts in selected locations.',9.4,grey)
    label(fig,.044,.163,'The other six rounds had identical weekly quantiles before and after filing. On Oct 14, the file change added seasonal peak targets, which are excluded here.',9.4,grey)
    label(fig,.044,.129,'The models trained on 2022–23 through 2025–26 flu histories with simulated reporting errors and learned future admissions and ED shares. The new model also',9.4,grey)
    label(fig,.044,.104,'learned revised recent weeks and used actual dates and holiday flags. Earlier B7 includes a model pretrained on historical ILI and uses half the reporting correction.',9.4,grey)
    label(fig,.044,.064,'The 2026–27 outcomes informed some model choices. These retrospective scores are useful for comparison and may overstate future gains.',9.4,grey)
    return fig

def detail():
    fig=page('How results change with geography and scoring',4,'All scorable references through December 12 for flu. Separate national forecasts are evaluated directly. ED scores are in percentage points.')
    xs=[.05,.294,.432,.571,.715,.864]
    for i,area in enumerate(['states','US']):
        y=.805-.265*i
        label(fig,.046,y,'States and DC' if i==0 else 'United States',12,teal,True)
        for x,title in zip(xs,['Forecast','Admissions WIS','Log admissions WIS','90% coverage¹','ED share WIS','90% coverage²']):
            label(fig,x,y-.035,title,9,navy,True,'left' if x==xs[0] else 'center')
        tab=s[(s.hub=='FluSight')&(s.area==area)&(s.issued=='All')].set_index(['target','model'])
        for j,name in enumerate(NAMES):
            adm=tab.loc[(FLU,name)]
            ed=tab.loc[(ED,name)]
            r=y-.071-j*.029
            if j%2==0:box(fig,.043,r-.014,.904,.028,'#f0f5f8')
            vals=[['Initial run','Submitted','New holiday model','50/50 blend','Earlier B7','Calendar-free'][j],f'{adm.wis:,.2f}',f'{adm.log1p_wis:.4f}',f'{adm.coverage90:.1%}',f'{ed.wis:.4f}',f'{ed.coverage90:.1%}']
            for x,v in zip(xs,vals):
                label(fig,x,r,v,9.5,navy,j in (2,3),'left' if x==xs[0] else 'center')
    label(fig,.045,.28,'¹ Admissions and ² ED coverage are the shares inside the forecast 5th–95th percentiles. Log scores apply log(1 + count) to forecasts and outcomes.',9,grey)
    label(fig,.045,.244,'Two fixed benchmarks',11,navy,True)
    label(fig,.045,.214,'Earlier B7 replays the October three-model refit on every issue. Calendar-free replays the three-model December release before any manual edits.',9.6,grey)
    label(fig,.045,.187,'Initial run instead uses the first archived forecast of each week. Where there was no earlier file or adjustment, the initial and submitted values coincide.',9.6,grey)
    label(fig,.045,.149,'Forecast inputs come from each archived Wednesday. All models are scored on the same published outcomes, through December 12 for both flu targets.',9.6,grey)
    label(fig,.045,.122,'The December 12 admissions report is preliminary. Only observed outcomes count. No issue after December 9 appears in the comparison.',9.6,grey)
    label(fig,.045,.075,'Source   /   FluSight weekly target data, archived Chromantis submissions and frozen model replays. Each forecast uses horizons 0–3.',9,teal,True)
    return fig

with PdfPages(OUT/'flu-archive.pdf') as pdf:
    for i,fig in enumerate([paths(FLU,1),paths(ED,2),scorepage(),detail()]):
        if i==0:fig.savefig(OUT/'flu-admissions.png',dpi=155)
        pdf.savefig(fig)
        plt.close(fig)

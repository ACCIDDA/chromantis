"""Compare the frozen December 26 review package with the flu_dec26.py sensitivity forecasts."""
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from flu_dec26 import OUT, HUB, PANEL, load
from resp_plots import INK, GREY, BLUE, ORANGE

ILI = PANEL.parents[1]/'raw/delphi_fluview_ilinet/snapshots/20261228T114101.396783Z'
VIOLET, PALE, LINE = '#6950ab','#d5efea','#dce4e9'
models = {'previous':('Previous method',GREY,':'), 'draft':('Original draft',ORANGE,'--'),
          'hedge_only':('Hedge only',VIOLET,'-.'), 'candidate':('Alternative',BLUE,'-')}
labels = ['Dec 26','Jan 2','Jan 9','Jan 16']
targets = ['wk inc flu hosp','wk inc flu prop ed visits']
names = pd.read_csv(HUB/'auxiliary-data/locations.csv',dtype=str).set_index('location')
data = pd.read_csv(OUT/'weekly.csv',dtype={'location':str})
q = data.pivot(index=['location','target','method'],columns=['output_type_id','horizon'],values='value').sort_index()
panel = load(PANEL)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LINE,lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=9)


def title(fig,headline,sub):
    fig.text(.055,.947,headline,fontsize=21,weight='bold',va='top')
    fig.text(.055,.878,sub,fontsize=11,color=GREY,va='top')


def plot_week(ax,code,i,small):
    style(ax)
    idx = list(panel['locations']).index(names.loc[code,'abbreviation'])
    scale = 100 if i else 1
    observed = panel['asof_targets'][-1,-6:,idx,3 if i else 0]*scale
    xs = np.arange(4)
    z = q.loc[(code,targets[i])]*scale
    ax.plot(np.arange(-6,0),observed,color=INK,marker='o',ms=3,lw=1.9)
    ax.axvline(-.5,color='#9cafb9',ls=':',lw=1)
    ax.fill_between(xs,z.loc['candidate',.05].values,z.loc['candidate',.95].values,color=PALE)
    for k,(_,color,ls) in models.items():
        main = k=='candidate'
        y = z.loc[k,.5].values
        ax.plot(xs,y,color=color,ls=ls,marker='o' if main else None,ms=4,lw=2.8 if main else 1.9)
    ax.set_xlim(-6.25,3.35)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%' if i else f'{x:,.0f}'))
    ax.set_xticks([-6,-3,0,1,2,3],['Nov 14','Dec 5',*labels])
    if small:
        ax.tick_params(labelsize=8)
    ax.set_title(('Flu share of ED visits' if i else 'Weekly flu admissions') if not small else
                 names.loc[code,'location_name']+('   /   ED share' if i else '   /   Admissions'),
                 loc='left',weight='bold',fontsize=10 if small else 13,pad=10)


def forecasts():
    order = ['US']+sorted(set(data.location)-{'US'})
    legend = [Line2D([],[],color=INK,label='Reported')]+[
        Line2D([],[],color=c,ls=ls,lw=2.4,label=name) for name,c,ls in models.values()]+[
        Patch(color=PALE,label='Alternative 90% interval')]
    with PdfPages(OUT/'locations.pdf') as pdf:
        for start in range(0,len(order),4):
            for locs in ([['US'],order[:4]] if not start else [order[start:start+4]]):
                small = len(locs)>1
                fig,axes = plt.subplots(len(locs),2,figsize=(14,12 if small else 6.75),squeeze=False)
                fig.subplots_adjust(left=.08,right=.97,top=.78 if small else .70,bottom=.11 if small else .22,hspace=.73,wspace=.2)
                title(fig,'Flu forecasts for December 26 and January' if small else 'US flu forecasts   /   How much should we hedge?',
                      'Weekly medians for the 2026–27 season using reports through December 19. Shading shows the alternative’s 5th to 95th percentiles.')
                fig.legend(handles=legend,ncol=6,loc='upper left',bbox_to_anchor=(.048,.842 if small else .82),frameon=False,fontsize=10)
                for row,code in enumerate(locs):
                    for i in range(2):
                        plot_week(axes[row,i],code,i,small)
                fig.text(.055,.061 if small else .112,'Hedge only adds 0%, 25%, 50% and 75% of the previous method to the draft by week. The previous method averages B7 and the earlier holiday model.',fontsize=9.2)
                fig.text(.055,.036 if small else .070,'The alternative refits the ED revision tree with absolute error and blends each week separately, giving the revised previous method 50%, 50%, 65% and 75%.',fontsize=9.2)
                if not small:
                    fig.savefig(OUT/'US-hedges.png',dpi=160)
                pdf.savefig(fig)
                plt.close(fig)


def revisions():
    train = pd.read_csv(OUT/'tree-labels.csv')
    revisions = pd.read_csv(OUT/'revisions.csv')
    pairs = train[train.all_zero]
    assert set(pairs.location)=={'WY'} and len(pairs)==16
    wy = pairs.groupby('week').mature_pct.mean()
    live = revisions[(revisions.location=='US')&(revisions.issue=='2026-12-23')]
    us = live.pivot(index='method',columns='week',values='estimate')
    fig,axes = plt.subplots(1,2,figsize=(14,6.5))
    fig.subplots_adjust(left=.07,right=.965,bottom=.23,top=.72,wspace=.20)
    title(fig,'Why the US flu ED estimate jumped',
          'A shared regression tree learned from 3,204 pairs of preliminary and later ED reports in 2025–26. Sixteen pairs came from one Wyoming backfill.')
    for ax in axes:
        style(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'))
    ax=axes[0]
    ax.set_title('Wyoming   /   Flu share of ED visits in 2025–26',loc='left',weight='bold',pad=12,fontsize=12)
    x = np.arange(len(wy))
    ax.bar(x,wy,color='#82bbba',width=.65,label='Report 12 weeks later')
    ax.plot(x,np.zeros_like(x),color=ORANGE,lw=2,marker='o',label='Initial or second report')
    ax.set_xticks(x[::2],pd.to_datetime(wy.index[::2]).strftime('%b %d'))
    ax.set_ylim(-.2,8)
    ax.legend(frameon=False,loc='upper left',fontsize=9)
    ax=axes[1]
    ax.set_title('US   /   Model inputs in December 2026',loc='left',weight='bold',pad=12,fontsize=12)
    for i,(k,name,c) in enumerate([('reported','Reported',INK),('original','Original tree',ORANGE),
            ('exclude_zero_histories','Omit zero histories',VIOLET),('absolute_error','Absolute error',BLUE)]):
        bars=ax.bar(np.arange(2)+(i-1.5)*.21,us.loc[k],width=.195,color=c,label=name)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks([0,1],['Dec 12','Dec 19'])
    ax.set_ylim(0,7.2)
    ax.legend(frameon=False,loc='upper left',ncol=2,fontsize=9)
    fig.text(.055,.116,'The original tree minimizes squared error in log revisions. The alternative uses absolute error on the same pairs, reducing the influence of exceptionally large backfills.',fontsize=9.5)
    fig.text(.055,.068,'The omission check excludes only training pairs whose 12-week ED history contained no positive observations. Wyoming remains in all forecasts.',fontsize=9.5,color=GREY)
    fig.savefig(OUT/'ED-revisions.png',dpi=160)
    plt.close(fig)


def history():
    w = pd.read_csv(ILI/'signal=wili/geo_type=nation/archive.csv.gz')
    w = w[(w.geo_value=='us')&(w.age_group=='all')].sort_values('report_time').drop_duplicates('reference_time',keep='last')
    w = w.set_index('reference_time').value.sort_index()
    rows = []
    for y in range(1997,2026):
        week = pd.date_range(f'{y}-12-25',freq='W-SAT',periods=1)[0]
        series = w.loc[pd.date_range(week-pd.Timedelta(weeks=3),periods=7,freq='W-SAT').strftime('%Y-%m-%d')]
        rows.append([y,week.date(),*series])
    d = pd.DataFrame(rows,columns=['year','week',*range(-3,4)]).set_index('year')
    d.to_csv(OUT/'national-wili.csv')
    hist = d[list(range(-3,4))].div(d[0],axis=0)*100
    assert hist.notna().all().all()
    fri = [y for y in hist.index if d.loc[y,'week'].day==26]
    print('ILI',w.index[-1],hist[3].nsmallest(5),hist.loc[fri,[1,3]])
    fig,axs = plt.subplots(1,2,figsize=(14,6.9))
    fig.subplots_adjust(top=.72,bottom=.21,left=.077,right=.96,wspace=.21)
    title(fig,'What happened after Christmas in earlier seasons?',
          'US weighted outpatient ILI, 1997–98 through 2025–26. Each series equals 100 in the Saturday-ending week containing December 25.')
    for ax in axs:
        style(ax)
        ax.axhline(100,color='#8c9aa5',lw=.9,ls=':')
        ax.set_ylim(0,180)
        ax.set_yticks([0,25,50,75,100,125,150,175])
    ax=axs[0]
    x=np.arange(-3,4)
    ax.plot(x,hist.T,color='#d3dce2',lw=1,alpha=.9)
    ax.plot(x,hist.median(),lw=2.7,color=INK,label='All 29 seasons, median')
    ax.plot(x,hist.loc[fri].median(),color=VIOLET,lw=2,ls='--',label='Four Friday Christmases, median')
    ax.plot(x,hist.loc[2003],color='#ae6b27',lw=2,label='2003–04, steepest drop')
    ax.set_xticks(x,['−3','−2','−1','Christmas','+1','+2','+3'])
    ax.set_title('Outpatient ILI around Christmas',loc='left',weight='bold',pad=14,fontsize=13)
    ax.legend(frameon=False,fontsize=9,ncol=1,loc='upper left')
    ax=axs[1]
    x=np.arange(4)
    ax.fill_between(x,hist[x].min(),hist[x].max(),color='#e5ebee',label='ILI range')
    ax.plot(x,hist[x].median(),lw=2.3,color=INK,label='ILI median')
    for k in ['draft','hedge_only','candidate']:
        label,c,ls=models[k]
        v=q.loc[('US',targets[1],k),.5].values
        ax.plot(x,100*v/v[0],lw=2.6,color=c,ls=ls,marker='o',ms=4,label=label)
    ax.set_xticks(x,labels)
    ax.set_title('Flu ED forecasts against historical ILI',loc='left',weight='bold',pad=14,fontsize=13)
    ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper left')
    fig.text(.055,.095,'ILI includes outpatient visits for several respiratory illnesses. The ED series measures influenza’s share of emergency visits. Only relative changes are compared.',fontsize=9.5)
    fig.text(.055,.05,'Source   CDC ILINet via Delphi, latest US weighted ILI available on December 28, 2026. The four Friday Christmases were 1998, 2009, 2015 and 2020.',fontsize=9.5,color=GREY)
    fig.savefig(OUT/'ILI-history.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    forecasts()
    history()
    revisions()

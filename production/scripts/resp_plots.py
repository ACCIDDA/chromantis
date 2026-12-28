"""Overview plots for review before sending the draft files to the Hubs."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from chromantis.production.hubs import HUBS, truth

INK, GREY, BLUE, ORANGE = '#142e44','#50697a','#00796f','#c4561d'
LIGHT, MID = '#dfeeee','#aadbd3'
plt.rcParams.update({'font.size':10,'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,
                     'xtick.color':GREY,'ytick.color':GREY,'font.family':'DejaVu Sans','pdf.fonttype':42})


def header(fig,title,subtitle,previous=False):
    fig.text(.055,.953,title,fontsize=22,weight='bold',va='top')
    fig.text(.055,.902,subtitle,color=GREY,fontsize=11,va='top')
    items = [Line2D([0],[0],color=INK,lw=2,label='Reported'),
             Line2D([0],[0],color=BLUE,lw=2,label='Draft median'),
             Patch(color=MID,label='50% interval'),Patch(color=LIGHT,label='90% interval')]
    if previous:
        items += [Line2D([0],[0],color=ORANGE,lw=1.8,ls='--',label='Previous method, same data')]
    fig.legend(handles=items,ncol=len(items),frameon=False,loc='upper left',bbox_to_anchor=(.049,.876),fontsize=10)


def draw(ax,hist,q,prop,prev=None,full=False):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#e0e7eb',lw=.8)
    ax.tick_params(axis='both',length=0,pad=5,labelsize=8.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=not prop,min_n_ticks=3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}%' if prop else f'{x:,.0f}'))
    start = q.index[0]-pd.Timedelta(weeks=12)
    h = hist.loc[start:q.index[0]-pd.Timedelta(days=1)].dropna().sort_index()
    if len(h):
        h = h.reindex(pd.date_range(h.index[0],q.index[0]-pd.Timedelta(weeks=1),freq='W-SAT'))
        ax.plot(h.index,h,color=INK,lw=1.75,marker='.',ms=5)
    ax.axvline(q.index[0]-pd.Timedelta(days=3.5),ls=':',color=GREY,linewidth=.9)
    for low,high,shade in [(.05,.95,LIGHT),(.25,.75,MID)]:
        ax.fill_between(q.index,q[low].values,q[high].values,color=shade,lw=0)
    ax.plot(q.index,q[.5],lw=2,color=BLUE,marker=None if full else 'o',ms=4)
    if prev is not None:
        ax.plot(prev.index,prev,color=ORANGE,ls='--',lw=1.6)
    ax.set_xlim(start-pd.Timedelta(days=1),q.index[-1]+pd.Timedelta(days=2))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(md.MonthLocator(interval=2) if full else md.WeekdayLocator(byweekday=md.SA,interval=3))
    ax.xaxis.set_major_formatter(md.DateFormatter('%b' if full else '%b %d'))


def metro(root):
    folder = root/'review/metrocast'
    data = pd.read_parquet(next(folder.glob('*Chromantis.parquet')))
    data['target_end_date'] = pd.to_datetime(data.target_end_date)
    ref = str(data.reference_date.iloc[0])
    hist = pd.read_csv(root/'metro/source/latest-data.csv',parse_dates=['target_end_date'])
    names = pd.read_csv(root/'metro/source/locations.csv').set_index('location').location_name
    q = data.groupby(['target','location','target_end_date']).value.quantile([.05,.25,.5,.75,.95]).unstack()
    q.to_csv(root/'metro/intervals.csv')
    with PdfPages(folder/'MetroCast.pdf') as pdf:
        page = 0
        for target in ('Flu hosp admits','Flu ED visits pct'):
            prop = 'ED' in target
            h = hist[hist.target==target]
            locs = sorted(q.loc[target].index.get_level_values(0).unique(),key=lambda l:names[l])
            for i in range(0,len(locs),9):
                page += 1
                fig,axes = plt.subplots(3,3,figsize=(15,11))
                fig.subplots_adjust(left=.066,right=.97,top=.78,bottom=.087,wspace=.27,hspace=.54)
                title = 'Flu share of emergency visits' if prop else 'California flu admissions'
                header(fig,title,f'MetroCast   /   {ref}   /   100 trajectories per location through June 12, 2027')
                for ax,loc in zip(axes.flat,locs[i:i+9]):
                    a = h[h.location==loc].set_index('target_end_date').observation
                    draw(ax,a.sort_index(),q.loc[(target,loc)],prop,full=True)
                    ax.set_title(names[loc],fontsize=10,loc='left',weight='bold',pad=8)
                for ax in list(axes.flat)[len(locs[i:i+9]):]:
                    ax.axis('off')
                text = ('Missing recent reports appear as gaps. The four-week model joins the full-season forecast at week three.'
                        if prop else 'The first forecast uses the change in statewide NHSN admissions since the last local report.')
                fig.text(.055,.028,text,fontsize=9,color=GREY)
                fig.text(.96,.028,str(page),ha='right',fontsize=9,color=GREY)
                pdf.savefig(fig)
                plt.close(fig)


def national(root):
    folder = root/'review'
    rows = []
    fig,axes = plt.subplots(3,2,figsize=(14,11.4))
    fig.subplots_adjust(left=.095,right=.95,top=.77,bottom=.09,hspace=.64,wspace=.25)
    for i,(hub,label) in enumerate([('flusight','Flu'),('covid','COVID-19'),('rsv','RSV')]):
        def load(path):
            d = pd.read_csv(path,dtype={'location':str,'output_type_id':str},parse_dates=['target_end_date'])
            return d[(d.output_type=='quantile')&d.target.str.startswith('wk inc')].assign(
                quantile_id=lambda a:a.output_type_id.astype(float))
        d = load(next((folder/hub).glob('*Chromantis.csv')))
        before = load(root/f'{hub}-previous.csv')
        spec = HUBS[hub]
        ref = d.reference_date.iloc[0]
        for j,target in enumerate(spec['targets']):
            ax = axes[i,j]
            prop = j==1
            scale = 100 if prop else 1
            def quant(df):
                return df[df.target==target].pivot(index=['location','target_end_date'],columns='quantile_id',values='value')*scale
            v,old = quant(d),quant(before)
            rows.append(v[[.05,.25,.5,.75,.95]].rename(columns=lambda x:'p'+str(round(x*100))).assign(
                previous_median=old[.5],target=target,units='percent' if prop else 'admissions').reset_index())
            q = v.loc['US']
            prior = old.loc['US'][.5]
            x = truth(lambda f:(Path(spec['clone'])/f).read_bytes(),target)
            h = x[x.location=='US'].set_index('date').value.sort_index()*scale
            draw(ax,h,q,prop,prior if prop or not i else None)
            ax.set_title(label+('   /   ED share' if prop else '   /   Hospital admissions'),loc='left',weight='bold',fontsize=12,pad=12)
            string = f'{q[.5].iloc[0]:.2f}%' if prop else f'{q[.5].iloc[0]:,.0f}'
            ax.set_title(string,loc='right',color=BLUE,weight='bold',fontsize=14,pad=12)
    header(fig,'US respiratory forecasts',f'Week ending {ref}   /   Numbers above each chart show the first forecast median. Shading covers the next four weekly estimates.',True)
    fig.text(.055,.024,'Observed values are preliminary Hub reports. COVID-19 and RSV admissions use the previous method unchanged.',color=GREY,fontsize=10)
    fig.savefig(folder/'US-forecasts.png',dpi=165)
    fig.savefig(folder/'US-forecasts.pdf')
    plt.close(fig)
    table = pd.concat(rows)
    table.to_csv(folder/'weekly-intervals.csv',index=False)
    print(table[table.location=='US'].round(4).to_string(index=False))


if __name__=='__main__':
    {'metro':metro,'national':national}[sys.argv[1]](Path(sys.argv[2]))

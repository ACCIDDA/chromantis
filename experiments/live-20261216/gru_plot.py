"""Compare the fixed COVID-19 and RSV releases on common weeks and locations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from score import ROOT

folder = ROOT/'scores'
fig, axes = plt.subplots(3,2,figsize=(12,9.3))
fig.subplots_adjust(left=.08,right=.965,top=.815,bottom=.24,wspace=.2,hspace=.49)
fig.text(.055,.945,'COVID-19 and RSV   /   State and DC forecast errors, 2026–27',size=18,weight='bold',color='#20324b')
for col,(hub,name,key) in enumerate([('covid','COVID-19','national'),('rsv','RSV','neighbors')]):
    d = pd.read_csv(folder/f'{hub}-tasks.csv')
    d = d[d.area=='states']
    fig.text(.08+.483*col,.857,f'{name}    •    Outcomes through {d.target_end_date.max()}',weight='bold',size=12)
    for row,(target,metric,label,scale) in enumerate([
        ('hosp','wis','Hospital admissions',1),('hosp','logwis','Log(1 + admissions)',1),
        ('visits','wis','Share of ED visits in percentage points',100)]):
        ax = axes[row,col]
        t = d[d.target.str.endswith(target)]
        vals = t.pivot(index=['reference_date','target_end_date','location','h'],columns='model',values=metric)*scale
        assert vals[[key,hub]].notna().all().all()
        g = vals.groupby(level='reference_date').mean()
        change = 100*(vals[key].mean()/vals[hub].mean()-1)
        for m,s,c in [(key,'New recurrent network','#006f66'),(hub,'Current ensemble','#bc5821'),('submitted','As filed','#424d59')]:
            ax.plot(g.index.str[5:],g[m],marker='o',ms=4,lw=2,ls='--' if m=='submitted' else '-',color=c,label=s)
        ax.set_title(f'{label}   ({change:+.1f}%)',loc='left',fontsize=11)
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#ced5df')
        ax.grid(axis='y',color='#e4e8ed')
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',length=0,labelsize=9,pad=5)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.045,.932),ncol=3,frameon=False)
for i,line in enumerate([
    'Lower weighted interval score (WIS) is better. Percent changes compare the new network with the current ensemble across all matched state forecasts.',
    'Saturday reference dates use the original Wednesday inputs. Each point averages observed horizons 0–3. The newest dates have fewer outcomes.',
    'Each network uses 12 weeks of its own disease’s admissions and ED history with simulated reporting errors, masking the newest week in 10% of examples.',
    'COVID-19 adds national trends. RSV adds nearby states and season summaries. Each learns four revised and four future weeks. We mix 16 fits.',
    'The current COVID-19 ensemble combines six models, and RSV combines four. Each learns future admissions and ED shares from simulated preliminary reports.',
    'All models fit 2022–23 through 2025–26. RSV admission labels start November 2, 2024. The dashed series shows each available filing including adjustments.'
]):
    fig.text(.055,.177-.026*i,line,fontsize=9,color='#304760')
fig.savefig(folder/'covid-rsv-comparison.pdf')

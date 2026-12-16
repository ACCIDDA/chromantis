"""Plot only paired forecast tasks for flu. One point per available issue."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from score import ROOT

folder = ROOT/'scores'
d = pd.read_csv(folder/'flusight-tasks.csv')
d = d[d.area=='states']
suffix = '' if {'holidays','shifted'}<=set(d.model) else '-preview'
names = {'holidays'+suffix:'Dates + holidays', 'shifted'+suffix:'Shifted dates', 'b7':'Earlier ensemble',
         'flusight':'No calendar', 'submitted':'As filed'}
colors = ['#006f66','#bb5b21','#4b70b5','#9b7898','#424d59']
fig, axes = plt.subplots(2,2,figsize=(12,8.3))
fig.subplots_adjust(left=.075,right=.96,top=.77,bottom=.27,wspace=.22,hspace=.48)
fig.text(.05,.94,'Flu   /   State and DC forecast error, 2026–27',size=19,weight='bold',color='#20324b')
latest = d.groupby('target').target_end_date.max()
dates = '    •    '.join(('Admissions' if t.endswith('hosp') else 'ED')+' through '+day for t,day in latest.items())
fig.text(.05,.894,('4 fits per new model, preliminary' if suffix else '16 fits per new model')+
         '    •    '+dates+'    •    Weighted interval score (WIS), lower is better',size=10)
for a,(target,stat,unit,by,mult) in zip(axes.flat,[
    ('hosp','wis','Admissions', 'reference_date',1),('hosp','wis','Admissions by horizon','h',1),
    ('hosp','logwis','Admissions on the log(1 + count) scale','reference_date',1),
    ('visits','wis','ED share in percentage points','reference_date',100)]):
    t = d[d.target.str.endswith(target)]
    w = t.pivot(index=['reference_date','target_end_date','location','h'],columns='model',values=stat)[list(names)].dropna()*mult
    assert len(w)==len(t[t.model=='submitted'])
    g = w.groupby(level=by).mean()
    xs = g.index.str[5:] if by=='reference_date' else ['Now','+1 week','+2 weeks','+3 weeks']
    for i,(k,name) in enumerate(names.items()):
        a.plot(xs,g[k],color=colors[i],label=name,marker='o',ms=4,lw=2.6 if i==0 else 1.6,
               ls='--' if i==4 else '-',zorder=9 if i==0 else 3)
    a.spines[['left','right','top']].set_visible(False)
    a.spines['bottom'].set_color('#ced5df')
    a.grid(axis='y',color='#e4e8ed')
    a.set_axisbelow(True)
    a.tick_params(axis='both',length=0,labelsize=9,pad=5)
    a.set_title(unit,loc='left',weight='bold',fontsize=11,pad=9)
    if by=='reference_date':
        print(unit,len(w),w.mean().round(5).to_dict())
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.043,.866),ncol=5,frameon=False)
for y,line in enumerate([
    'Both new neural networks use 12 weeks of flu admissions and ED share, with simulated reporting errors and occasional masking of the newest week.',
    'Both learn revised values for the last four weeks and the next four. One uses actual dates and holiday flags. The other shifts training dates by up to 35 days.',
    'The two earlier three-model ensembles learn future admissions and ED share from simulated preliminary histories. One includes a model pretrained on historical ILI.',
    'The December ensemble omits calendar inputs. All four approaches fit 2022–23 through 2025–26. Filed forecasts reflect each week’s choices and adjustments.',
    'Each replay uses that Wednesday’s archived inputs. Dates indicate Saturday references. Recent dates have fewer observed horizons. Overlapping weeks share outcomes.'
]):
    fig.text(.05,.182-.031*y,line,fontsize=9,color='#304760')
fig.savefig(folder/('flu-comparison'+suffix+'.pdf'))

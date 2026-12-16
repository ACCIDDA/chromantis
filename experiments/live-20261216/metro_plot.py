"""Show the range from changing the sampling seed, and the score of each weekly rule."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from score import ROOT

folder = ROOT/'scores'
s = pd.read_csv(folder/'metro-resampling.csv')
scores = pd.read_csv(folder/'metro-tasks.csv')
scores = scores[scores.target=='Flu ED visits pct']
t = s.groupby(['seed','short'])[['total','count']].sum()
w = (t.total/t['count']).unstack()
g = scores.groupby(['reference_date','model']).wis.mean().unstack()
plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
                     'font.size':10, 'axes.axisbelow':True,'text.color':'#1c3046','axes.edgecolor':'#b8c8d6'})
fig, (a,b) = plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={'width_ratios':[1,1.45]})
fig.subplots_adjust(left=.065,right=.98,top=.76,bottom=.32,wspace=.23)
fig.text(.04,.91,'MetroCast   /   How much weight should the four-week model get?',fontsize=17,weight='bold')
fig.text(.04,.852, f'Flu ED share   •   {scores.reference_date.nunique()} forecasts from Oct 24 to Dec 12, 2026   •   {len(scores[scores.model=="short50"]):,} observed location–week pairs through {scores.target_end_date.max()}')
for ax in [a,b]:
    ax.grid(axis='y', color='#e0e8ee')
    ax.tick_params(length=0, pad=6)
a.set_title('40 choices of 100 trajectories',loc='left',weight='bold',pad=10)
for x,c in enumerate(w):
    a.scatter(x+np.linspace(-.1,.1,len(w)),w[c].sort_values(),s=10,alpha=.45,color='#5e819e')
    a.plot([x-.19,x+.19],[w[c].mean()]*2,color='#0f7066',lw=3)
a.set_xticks(range(len(w.columns)),[f'{c}%' for c in w])
a.set_ylabel('WIS in percentage points   ↓ better')
a.set_xlabel('Four-week model weight   •   green bars show means',fontsize=9,labelpad=10)
b.set_title('Rules we can use on forecast day',loc='left',weight='bold',pad=10)
for key,label,color in [('submitted','As filed','#838d9b'),('short50','50% fixed draw','#17548e'),('representative75','75% representative draw','#c75422'),('short100','100% four-week','#007668')]:
    b.plot(g.index.str[5:],g[key],marker='o',ms=4,color=color,lw=2,label=label)
b.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=8,frameon=False,columnspacing=1)
fig.text(.04,.135,'Both networks trained on revised local flu ED percentages in 2022–23 through 2025–26 to predict future percentages. The four-week model also reads state history.',fontsize=9)
fig.text(.04,.09,'Each forecast uses the original weekly inputs. The other model predicts the whole season. Both are scored at horizons 0–3 on available 2026–27 reports.',fontsize=9)
fig.text(.04,.045,'The representative draw approximates the full mixture across all locations before looking at outcomes. Filed forecasts include the adjustments made that week.',fontsize=9)
fig.savefig(folder/'metro-comparison.pdf')

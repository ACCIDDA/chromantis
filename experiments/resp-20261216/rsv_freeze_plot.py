"""How much does the duration of an RSV reporting interruption matter?"""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from rsv_frozen import real_delays, OUT


def plot():
    d = real_delays().query('target=="nhsn_rsv_admissions" and age>=1')
    assert d.n.eq(51).all() and d.ref.nunique()==10
    d.to_csv(OUT/'rsv-admission-delays.csv',index=False)
    s = d.groupby(['season','age','ref','model'])[['wis','c90']].mean().unstack()
    ink,teal,rust = '#203549','#007569','#b65222'
    fig,(a,b) = plt.subplots(1,2,figsize=(13.5,8.1),gridspec_kw=dict(width_ratios=[1.1,1]))
    fig.subplots_adjust(left=.14,right=.94,top=.747,bottom=.373,wspace=.3)
    fig.text(.05,.921,'RSV admissions   /   Can a network help when the latest report is late?',fontsize=17.5,weight='bold',color=ink)
    fig.text(.05,.863,'Each row covers 204 forecasts across 50 states and DC at four leads. Scores are averaged over two learning rates and two spatial designs.',fontsize=10.5)
    fig.text(.05,.805,'Trees alone',color=rust,weight='bold')
    fig.text(.185,.805,'Equal network and tree quantiles',color=teal,weight='bold')
    fig.text(.50,.805,'Dates mark Wednesdays when forecasts were made.',fontsize=10)
    labels = []
    for i,((season,lag,ref),r) in enumerate(s.iterrows()):
        y = 9-i+(.45 if i<3 else 0)
        day = pd.Timestamp(ref)-pd.Timedelta(days=3)
        labels.append((y,day.strftime('%b %-d, %Y')+f'   ·   {lag} wk'))
        a.plot([r.wis.tree,r.wis.equal],[y,y],color='#c4cccc',lw=2)
        b.plot([r.c90.tree,r.c90.equal],[y,y],color='#c4cccc',lw=2)
        for k,color,m in [('tree',rust,'o'),('equal',teal,'D')]:
            a.scatter(r.wis[k],y,color=color,marker=m,s=29,zorder=3)
            b.scatter(r.c90[k],y,color=color,marker=m,s=29,zorder=3)
        a.text(max(r.wis.tree,r.wis.equal)+2,y,f'{100*(r.wis.equal/r.wis.tree-1):+.0f}%',va='center',fontsize=9,color=ink)
    for ax in (a,b):
        ax.tick_params(length=0,pad=7,labelsize=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e3e8e7',lw=.7)
        ax.axhline(6.73,color='#b2bdbb',lw=.9)
        ax.set_ylim(-.64,10.15)
    a.set_yticks(*zip(*labels))
    b.set_yticks([])
    a.set_title('Admission WIS    /    Lower is better',weight='bold',pad=12,fontsize=11.5)
    b.set_title('Share inside the 90% interval',weight='bold',pad=12,fontsize=11.5)
    a.set_xlim(0,84)
    b.set_xlim(.48,1.02)
    b.xaxis.set_major_formatter(PercentFormatter(1,0))
    b.axvline(.9,color=ink,ls='--',lw=1.1)
    fig.text(.05,.288,
        'The upper rows show three isolated delays. The seven lower rows are one interruption. Percentages show the change in WIS from adding the network.\n'
        'The recurrent network used four neighboring states, alone or averaged with national context, and learned weekly changes without a season summary. The pooled\n'
        'boosted trees learned changes from the last available level. Both learned from simulated preliminary reports with national gaps and revised admissions and ED\n'
        'labels. Each fit held out the test season from 2022–23 through 2025–26. Only one other season supplied admissions after mandatory reporting began.\n'
        'Archived Wednesday replays left gaps unfilled. Weeks with no admission history are excluded. Low early-season counts make percentage changes sensitive to\n'
        'small differences. The equal blend was chosen after reviewing these winters. The delayed reports here are real, so the seasons and delay lengths differ.',
        fontsize=9.4,va='top',linespacing=1.5,color=ink)
    fig.savefig(OUT/'rsv-admission-delays.png',dpi=165)


if __name__=='__main__':
    plot()

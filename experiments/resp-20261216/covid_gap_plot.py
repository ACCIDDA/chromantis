"""Check which issues account for the raw-WIS reversal between two COVID decoders."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('data/experiments')
OUT = Path('output/resp-20261216')


def plot(study, suffix, filename):
    with np.load(ROOT/'rp16-strict/archived/covid-2025-2026.npz') as f:
        age = f['age'][:,0,f['locations']!='US']
        assert (age==age[:,:1]).all()
        weeks = pd.Series(age[:,0],index=f['dates'][:,0].astype(str))
    assert weeks[weeks>0].to_list()==list(range(1,8))
    data = []
    fig, ax = plt.subplots(figsize=(10,5.8))
    fig.subplots_adjust(left=.09,right=.955,top=.735,bottom=.30)
    for decoder,label,color in [('growth','Sampled growth','#116666'),('quantile','Direct quantiles','#a14a18')]:
        model = f'{decoder}.slow.paths{suffix}'
        all_scores = pd.read_csv(ROOT/study/'paired'/model/'issues.csv')
        d = all_scores.query("season=='2025-2026' and target=='nhsn_covid_admissions' and kind=='mixture'").copy()
        d['wis'] = d.wis_sum/d.n
        d['age'] = d.ref.map(weeks)
        assert d.age.notna().all()
        for view,g in d.groupby('inputs'):
            assert g.ref.is_unique and len(g)==len(weeks)
            for stale,h in g.groupby(g.age>0):
                data.append(dict(model=model,view=view,stale=stale,n=h.n.sum(),wis=h.wis_sum.sum()/h.n.sum()))
            w = g.set_index('ref').wis.loc[weeks.loc['2025-09-13':'2025-12-06'].index]
            x = np.arange(len(w))
            ax.plot(x,w,'o-' if view=='archived' else 'o--',lw=2,ms=4,color=color,
                    label=label+(' · gaps left missing' if view=='archived' else ' · gaps filled'))
    stale = np.flatnonzero(weeks.loc[w.index].values>0)
    ax.axvspan(stale[0]-.45,stale[-1]+.45,color='#f6eee4',zorder=-1)
    ax.set_xticks(x,[pd.Timestamp(day).strftime('%b %d') for day in w.index],fontsize=8)
    ax.set_yscale('log')
    ax.set_yticks([10,30,100,300,1000],['10','30','100','300','1,000'])
    ax.set_ylabel('Admission WIS  (logarithmic axis)')
    ax.set_xlim(-.3,len(w)-.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',alpha=.24)
    fig.text(.05,.93,'COVID-19 admissions   /   Seven weeks of stale reports in fall 2025',fontsize=16,weight='bold')
    fig.text(.05,.867,'Shaded dates had admission reports one to seven weeks old. Scores use raw counts for states and DC, horizons 0–3. Lower is better.',fontsize=10)
    fig.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,.85),frameon=False,fontsize=9.5)
    fig.text(.05,.19,'Forecast reference week ending in 2025. Both national GRUs used six-week histories to find similar past epidemics. Each combined\neight fits at learning rate 0.00025. Training used simulated preliminary reports from 2022–23 through 2024–25 and revised COVID\nadmissions and ED shares for four past and four future weeks. The same fitted models saw corrected Wednesday inputs in 2025–26\nwith archived gaps left missing or filled retrospectively with revised values.',va='top',fontsize=9,linespacing=1.4)
    fig.savefig(OUT/f'{filename}.png',dpi=165)
    print(pd.DataFrame(data).round(3).to_string(index=False))


def training_gaps():
    from outage_switch import ages, read_scores
    root = ROOT/'rp16-covid-outages'
    fig, axes = plt.subplots(1,2,figsize=(11,6))
    fig.subplots_adjust(left=.08,right=.96,top=.72,bottom=.325,wspace=.24)
    for condition,label,color in [
            ('unchanged','No added gaps','#273455'),
            ('oneweek25','One week hidden in 25%','#a4542a'),
            ('outage08','Variable gap in 8%','#008675'),
            ('outage25','Variable gap in 25%','#7762b5')]:
        scores = read_scores(root,'growth.base.paths.'+condition,False)
        g = scores.query("season=='2025-2026' and inputs=='archived' and target=='nhsn_covid_admissions'")
        g = g.merge(ages('covid','2025-2026'),on='ref',validate='1:1').query('age>0').sort_values('age')
        assert g.age.tolist()==list(range(1,8)) and g.n.sum()==1428
        for ax,metric in zip(axes,['wis','logwis']):
            ax.plot(g.age,g[metric],'o-',lw=2.5 if condition=='outage08' else 1.7,
                    ms=5,color=color,label=label)
    for ax,title in zip(axes,['WIS on admission counts','WIS on log(1 + admissions)']):
        ax.set_title(title,loc='left',fontsize=11,pad=10)
        ax.set_xticks(range(1,8))
        ax.set_xlabel('Weeks since last admission report',labelpad=8)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    fig.text(.055,.93,'COVID-19   /   Training for longer gaps helped from week three of one outage',fontsize=15,weight='bold')
    fig.text(.055,.875,'Archived Wednesday inputs, October 4 to November 15, 2025 reference dates. All 1,428 state and DC tasks at horizons 0–3. Lower is better.',fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.5,.857),frameon=False,fontsize=9.5)
    fig.text(.055,.195,'Each line combines eight newly fitted national GRUs that sample growth paths using matched historical continuations. Training used simulated\npreliminary COVID reports from 2022–23 through 2024–25 and revised admissions and ED shares for four recent and four future weeks.\nPercentages give the share of training episodes with both signals hidden across all states. Variable gaps covered one to six weeks or all 12.\nEvaluation left gaps unavailable. No Hub ensemble files were present for these seven dates. The dates represent one prolonged disruption.',
             va='top',fontsize=9,linespacing=1.4)
    fig.savefig(OUT/'covid-training-gaps.png',dpi=165)


if __name__=='__main__':
    plot('rp16-covid-paths','','covid-report-gap')
    training_gaps()

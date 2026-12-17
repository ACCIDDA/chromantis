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


if __name__=='__main__':
    plot('rp16-covid-paths','','covid-report-gap')

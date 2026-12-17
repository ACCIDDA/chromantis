"""Show how the effect of a tree fallback varies with the availability of flu reports."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path('output/resp-20261216')


def export_examples():
    folder = Path('data/experiments/rp16-blend/2026-2027-archived-holidays')
    with np.load(folder/'examples.npz') as f:
        # One member identifier links all states and both targets in the same issue.
        x = f['half_gaps']
        assert x.shape==(9,128,4,2,52)
        i,m,l = np.indices((9,128,52)).reshape(3,-1)
        rows = dict(issue=f['dates'][i,0]-3,member=f['member'][m],location=f['locations'][l],
                    weekly_source=np.where((f['age'][i,:,l]==0).all(1),'B7 and holiday','pooled trees'))
        for h in range(4):
            rows[f'week_end_{h}'] = f['dates'][i,h]
            rows[f'admissions_{h}'] = x[i,m,h,0,l].astype(int)
            rows[f'ed_percent_{h}'] = x[i,m,h,1,l]*100.
    pd.DataFrame(rows).to_csv(OUT/'flu-fall-paths.csv.gz',index=False)


if __name__=='__main__':
    export_examples()
    raw = pd.read_csv(OUT/'rp16-blend-uncertainty.csv')
    d = raw.query("inputs=='archived' and model=='half_gaps' and baseline=='half'")
    weekly = pd.read_csv(OUT/'rp16-blend-weekly.csv').query("inputs=='archived' and model=='half_gaps'")
    n = weekly.pivot(index=['target','season'],columns='group',values='n')
    fig,axes = plt.subplots(1,3,figsize=(12.5,6.4))
    fig.subplots_adjust(left=.156,right=.965,bottom=.39,top=.72,wspace=.20)
    fig.text(.04,.92,'Flu    |    Do trees help when a local report is missing?',fontsize=17,weight='bold')
    fig.text(.04,.855,'Change in state and DC weighted interval score (WIS) from using the equal blend everywhere. Negative values favor the tree fallback.',fontsize=10)
    columns = [('nhsn_flu_admissions','wis','Admissions'),('nhsn_flu_admissions','logwis','Log admissions'),
               ('nssp_flu_proportion','wis','ED visit shares')]
    for j,(ax,(target,metric,title)) in enumerate(zip(axes,columns)):
        table = d[(d.target==target)&(d.metric==metric)].sort_values('season').reset_index()
        assert len(table)==3
        y = np.arange(len(table))
        pct = table.change_pct.to_numpy()
        ax.axvline(0,lw=1,color='#8b929e')
        label = []
        for i,r in table.iterrows():
            names = ['2024–25','2025–26','Fall 2026']
            a = n.loc[target,r.season]
            assert a.states==r.n and a.states==a.either_gap+a.both_fresh
            label.append(names[i])
            color = '#0b716c' if pct[i]<0 else '#b95731'
            ax.hlines(i,r.omit1_min,r.omit1_max,color=color,lw=2)
            ax.scatter(pct[i],i,s=50,zorder=2,color=color)
            ax.text(pct[i],i-.17,f'{pct[i]:+.1f}%',ha='center',va='bottom',fontsize=10,weight='bold',color=color)
        ax.set_title(title,pad=12,weight='bold',fontsize=11)
        ax.set_ylim(2.38,-.65)
        ax.set_yticks(y,label if j==0 else [])
        lo,hi = min(table.omit1_min.min(),0),max(table.omit1_max.max(),0)
        ax.set_xlim(lo-.2*(hi-lo),hi+.2*(hi-lo))
        ax.xaxis.set_major_formatter('{x:g}%')
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.grid(axis='x',alpha=.12)
        ax.spines[:].set_visible(False)
    fig.text(.04,.295,'Lines show the range after dropping each issue in turn. The panels use different scales. All 23 weekly quantiles are preserved in the sampled paths.',fontsize=9.5)
    fig.text(.04,.24,'B7 (three neural models) and the exact-date holiday network each supply half of every weekly quantile. Pooled boosted trees replace the blend for all four\n'
        'weeks when the newest local admissions or emergency department (ED) report is missing. Models trained on simulated preliminary reports and revised future\n'
        'admissions and ED shares. The holiday network and one B7 model also reconstructed recent weeks. Two B7 models use Kinsa and one pretrained on historical ILI.\n\n'
        'Each held-out season used the other three seasons of 2022–23 through 2025–26. The Oct 14–Dec 9, 2026 replay used all four for fitting, with outcomes through\n'
        'Dec 12. All evaluations use archived reports at the Hub cutoff. The fallback covered 91% of admissions tasks in 2024–25 and 21% in 2025–26. In fall 2026, 54 of 1,530\n'
        'admission forecasts and 52 of 1,514 ED forecasts switched to trees. These comparisons are retrospective.',va='top',fontsize=9,linespacing=1.42)
    fig.savefig(OUT/'flu-blend-fallback.png',dpi=165)

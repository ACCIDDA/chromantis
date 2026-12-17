"""Paired COVID decoder and history comparisons using October–May scores."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path('data/experiments/rp16-covid-paths')
out = Path('output/resp-20261216')
gap_filled = 'ranking-0017d5e42ac7'


def plot(folder):
    scores = pd.read_csv(root/folder/'headline-seed-scores.csv')
    use = scores.query("history=='corrected' and geography=='states_dc' and scale=='log'")
    assert use.seasons.eq(2).all() and use.target.eq('wk inc covid hosp').all()
    d = use.pivot(index='seed',columns='name',values='score')
    assert d.shape==(8,12) and d.notna().all().all()
    reference = d['growth.slow.paths']
    contrasts = [('Direct quantiles with\nhistorical matches','quantile.slow.paths'),
                 ('Direct quantiles with\nrecent trends only','quantile.slow.prefix'),
                 ('Sampled growth with\nrecent trends only','growth.slow.prefix'),
                 ('Sampled growth with\nno added summaries','growth.slow.none')]
    fig,ax = plt.subplots(figsize=(10,5.9))
    fig.subplots_adjust(left=.27,right=.86,top=.77,bottom=.29)
    fig.text(.04,.93,'COVID-19 admissions  /  Does sampling trajectories cost accuracy?',fontsize=16,weight='bold')
    text = 'revised values filling archive gaps' if folder==gap_filled else 'archive gaps left unavailable'
    fig.text(.04,.865,'State and DC log WIS, horizons 0–3, October–May  •  Corrected Wednesday inputs with '+text,fontsize=10)
    fig.text(.04,.815,'Sampled growth with historical matches minus each alternative. Negative values favor sampled growth with matches.',fontsize=10)
    ax.axvline(0,color='#9eaaa9',lw=1)
    for i,(_,key) in enumerate(contrasts):
        delta = (reference-d[key]).to_numpy()
        ax.scatter(delta,i+np.linspace(-.17,.17,len(delta)),s=30,color=np.where(delta<0,'#10796d','#bb582a'))
        ax.scatter(delta.mean(),i,marker='D',s=65,color='#183044',edgecolor='white',zorder=3)
        ax.text(1.02,i,f'{delta.mean():+.4f}    {(delta<0).sum()}/8',transform=ax.get_yaxis_transform(),va='center',fontsize=10)
    ax.set_yticks(range(len(contrasts)),[k for k,_ in contrasts])
    ax.set_ylim(3.55,-.55)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='x',alpha=.17)
    ax.set_axisbelow(True)
    fig.text(.04,.175,'Each dot pairs two fits with the same seed. Diamonds and right labels give the mean difference and paired wins.',fontsize=10)
    fig.text(.04,.12,'National GRUs used simulated preliminary COVID reports and learned revised admissions and ED shares for four recent and four\nfuture weeks. Each fit held out 2024–25 or 2025–26 and trained on the other three seasons from 2022–23 through 2025–26.\nAll models here used learning rate 0.00025. Historical matches summarize what followed 128 similar six-week histories.',fontsize=9,va='top',linespacing=1.35)
    fig.savefig(out/('covid-draws-'+('filled' if folder==gap_filled else 'archived')+'.png'),dpi=165)


if __name__=='__main__':
    plot(sys.argv[1] if len(sys.argv)>1 else gap_filled)

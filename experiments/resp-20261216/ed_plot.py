"""Show where tree quantiles improve the neural flu ED forecast and where timing changes."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

out = Path('output/resp-20261216')
d = pd.read_csv(out/'flu-ed-trees-uncertainty.csv')
d = d.query("inputs == 'archived' and model == 'mix' and baseline == 'half'")
rows = ['wis','peak_wis','large_brier','peak_week_rps','direction_rps']
labels = ['Weekly ED share','Peak size','Large reversal','Peak week','After a rise']
fig,axes = plt.subplots(1,3,figsize=(13,7.6),sharex=True)
fig.subplots_adjust(left=.15,right=.97,bottom=.33,top=.76,wspace=.09)
fig.text(.04,.925,'Flu ED forecasts improve weekly, but peak timing depends on the season',fontsize=17,weight='bold')
fig.text(.04,.87,'Change in state and DC scores after giving pooled quantile trees half the weight. Lower scores are better.',fontsize=11)
for j,(season,label) in enumerate(zip(['2024-2025','2025-2026','2026-2027'],
                                      ['2024–25 held out','2025–26 held out','Fall 2026 retrospective'])):
    ax = axes[j]
    tab = d[d.season==season].set_index('metric')
    ax.axvline(0,color='#647380',lw=1)
    for y,m in enumerate(rows[::-1]):
        t = tab.loc[m]
        z = t.change_pct
        color = '#007568' if z<0 else '#AD4820'
        if j!=2:
            ax.plot([t.block_p05,t.block_p95],[y,y],color=color,lw=2)
        ax.scatter(z,y,color=color,s=45,zorder=3)
        ax.text(z,y+.19,f'{z:+.1f}%',fontsize=9.5,color=color,ha='center',weight='bold')
        if y<4:
            ax.axhline(y+.56,color='#e4e7ea',lw=.8)
    ax.set(xlim=(-26,26),ylim=(-.4,4.56))
    ax.set_title(label,weight='bold',fontsize=12,pad=12)
    ax.set_yticks(range(5),labels[::-1] if j==0 else [])
    ax.set_xticks([-20,-10,0,10,20])
    ax.xaxis.set_major_formatter(PercentFormatter(100,0))
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.spines[:].set_visible(False)
fig.text(.04,.245,'Lines show the middle 90% of resamples of four consecutive issue weeks, keeping states together. Fall has only nine issues.',fontsize=10,weight='bold')
fig.text(.04,.202,
    'Both forecasts use the same 4-week neural paths, mapped to weekly quantiles from either equal parts B7 and the exact-date holiday network or that blend averaged\n'
    'with boosted trees. All learned from simulated preliminary reports and revised flu admissions and ED shares in the other three seasons of 2022–23 through 2025–26.\n'
    'Fall used all four seasons for training and October 14 through December 9, 2026 for replay. All evaluations used archived Wednesday inputs with gaps left missing.\n'
    'Weekly share and peak size use weighted interval score. Reversals use Brier score. Peak week and the direction after a rise use ranked probability scores.\n'
    'All 540 rises in 2024–25 had a one-week ED reporting delay. In 2025–26, 485 of 497 had current reports. The effect of delay is confounded with season.',
    va='top',fontsize=9.2,linespacing=1.5)
fig.savefig(out/'flu-ed-trees.png',dpi=170)

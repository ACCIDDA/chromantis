"""Weekly errors and accuracy of the sampled four-week maximum around Christmas."""
import sys
import textwrap

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from christmas import saturday
from fall import OUT
from flu_winter import contrasts


def plot(study):
    assert study in ('flu-pulse','flu-winter-forward','flu-winter-confirm')
    weeks = pd.read_csv(OUT/f'rp16-{study}-draws-issues.csv')
    paths = pd.read_csv(OUT/f'{study}-paths.csv').query("area=='states'")
    if study=='flu-pulse':
        effects = list(contrasts(weeks,['wis','logwis']))
        effects.extend(contrasts(paths,['peak_week_rps','peak_wis','reversal_brier','large_brier']))
        pd.DataFrame(effects).to_csv(OUT/f'{study}-comparisons.csv',index=False)
    ink,rust,teal = '#183550','#ad501f','#008479'
    fig,axes = plt.subplots(2,2,figsize=(12.4,9.6),sharey='row')
    fig.subplots_adjust(top=.77,bottom=.25,left=.10,right=.96,wspace=.13,hspace=.38)
    fig.text(.058,.934,'Flu admissions    /    When did learning holiday effects help?',fontsize=18,weight='bold',color=ink)
    fig.text(.058,.887,'Each point scores forecasts issued that Wednesday for 50 states and DC. Lower scores are better in both rows.',
             color=ink,fontsize=11)
    fig.legend([Line2D([],[],color=c,lw=2.5,marker=m) for c,m in [(rust,'o'),(teal,'s')]],
               ['Calendar features alone','Calendar features plus learned holiday offsets'],frameon=False,
               ncol=2,loc='center',bbox_to_anchor=(.5,.842),fontsize=11)
    for col,s in enumerate(['2024-2025','2025-2026']):
        for row,(d,metric,label) in enumerate([(weeks,'wis','Weekly WIS'),(paths,'peak_week_rps','Peak week score')]):
            ax = axes[row,col]
            a = d[(d.inputs=='archived')&(d.target=='nhsn_flu_admissions')&(d.season==s)].copy()
            a[['rate','decoder','gap','offset']] = a.model.str.split('.',expand=True)
            a = a[a.gap.isin(['ed','both'])&a.offset.isin(['baseline','relative'])]
            a['week'] = (a.ref.to_numpy(dtype='datetime64[D]')-saturday(s[:4])).astype(int)//7
            a = a[a.week.abs()<=4]
            g = a.groupby(['week','offset'])
            assert g.size().eq(4).all() and a.n.eq(204 if row==0 else 51).all()
            scores = g[metric].mean().unstack()
            ix = scores.index.to_numpy()
            assert len(ix)==(9 if row==0 else 5)
            ax.axvspan(-.36,.36,color='#eef1f5')
            for key,c,m in [('baseline',rust,'o'),('relative',teal,'s')]:
                ax.plot(ix,scores[key],color=c,marker=m,lw=2.3,ms=5)
            dates = pd.DatetimeIndex(saturday(s[:4])+7*ix-3)
            ax.set_xticks(ix,dates.strftime('%b %-d'),rotation=32 if row==0 else 0,ha='right' if row==0 else 'center')
            ax.set_xlim(ix.min()-.4,ix.max()+.4)
            ax.tick_params(length=0,labelcolor=ink,labelsize=9,pad=6)
            ax.spines[:].set_visible(False)
            ax.grid(axis='y',color='#dde8ee')
            if col==0:
                ax.set_ylabel(label,weight='bold',color=ink,labelpad=10)
            if row==0:
                ax.set_title(s.replace('-','–'),weight='bold',color=ink,pad=10)
    for row in axes:
        row[0].set_ylim(0,max(a.dataLim.ymax for a in row)*1.07)
    years = ('Each fit used the preceding two seasons. Before August 2024, ED histories were revised and only admissions received reporting corrections. '
             if study.endswith('forward') else
             'Each fit omitted the test season from 2022–23 through 2025–26. The first test uses a later winter in training. ')
    text = (years+'Both neural networks learned revised admissions and ED shares for four recent and four future weeks from simulated preliminary histories. '
            'The second learned Christmas and New Year offsets relative to the last report. Scores average two learning rates and two reporting delays, '
            'each using 4,096 paths from eight fits. Archived Wednesday gaps stayed missing. Peak week uses the ranked probability score for the highest '
            'of four weeks in the five forecasts spanning either holiday. Shading marks Christmas week. Both winters influenced model selection.')
    fig.text(.058,.182,textwrap.fill(text,145),color=ink,fontsize=9.4,va='top',linespacing=1.47)
    fig.savefig(OUT/f'{study}-by-issue.png',dpi=165)


if __name__=='__main__':
    plot(sys.argv[1])

"""Compare the same three models before and after retraining with fresh seeds."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from figures import INK, MUTED, NAMES, OUT, RECIPES

REPEAT = dict(flu='mlp-256-ordered-delay0.5', rsv='neighbors-strength1.0-delay0.0', covid='gru-prefix-both')
METHODS = dict(native='Original draws', half='50/50 weekly', shift='Full shift', half_shift='Half shift')
FIRST, SECOND = '#96601b', '#007669'


def collect(suffix):
    parts = []
    for disease, recipe in RECIPES.items():
        for group, arm in [('architecture',recipe), ('reports',REPEAT[disease])]:
            study = f'rp18-{disease}-{group}'
            table = pd.read_csv(OUT/f'{study}-{suffix}.csv')
            subset = table[table.recipe.isin(['base.'+arm,'slow.'+arm])]
            keys = ['season','target','model'] + (['horizon'] if suffix=='horizons' else [])
            by = subset.groupby(keys)
            assert (by.recipe.nunique()==2).all() and (by.size()==2).all()
            assert (by.tasks.nunique()==1).all()
            expected = 8 if group=='architecture' or disease!='covid' else 3
            assert len(subset)==(40 if group=='architecture' else 48)*(4 if suffix=='horizons' else 1)
            parts.append(by.mean(numeric_only=True).reset_index().assign(
                disease=disease, recipe=arm, study=study, seeds_per_rate=expected,
                batch='first' if group=='architecture' else 'repeat'))
    df = pd.concat(parts, ignore_index=True)
    fixed = df[df.model=='matched'].groupby([c for c in keys if c!='model']).wis
    np.testing.assert_allclose(fixed.min(),fixed.max(),atol=1e-10)
    df.to_csv(OUT/f'repeat-{suffix}.csv', index=False)
    return df


def draw(data):
    fig, axes = plt.subplots(1,2,figsize=(14.8,14.8))
    fig.subplots_adjust(left=.247,right=.954,top=.852,bottom=.242,wspace=.13)
    fig.text(.042,.956,'Weekly forecast accuracy with fresh training seeds',fontsize=22,weight='bold')
    fig.text(.042,.925,'Change in weighted interval score (WIS) from the fixed weekly benchmark for each target. Negative values are better.',fontsize=13)
    handles = [Line2D([],[],marker=m,color=c,markerfacecolor="white" if m=="o" else c,linestyle='none',markersize=8,label=l)
               for m,c,l in [('o',FIRST,'First fit'),('D',SECOND,'Fresh seeds')]]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.034,.896),frameon=False,
               ncol=2,handletextpad=.35,fontsize=11)
    fig.text(.355,.892,'The half shift was tested only in the repeat. The same evaluation seasons were used throughout.',fontsize=10.8,color=MUTED)
    targets = [(f'nhsn_{d}_admissions',NAMES[d]+' admissions') for d in NAMES]
    targets += [(f'nssp_{d}_proportion',NAMES[d]+' ED share') for d in NAMES]
    for col,(season,title) in enumerate([('2025-2026','2025–26 forward'),('2024-2025','2024–25 retrospective')]):
        ax=axes[col]
        ax.set_title(title,fontsize=14,weight='bold',pad=12)
        ax.set_ylim(28.1,-.85)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        ax.tick_params(length=0,pad=8,labelsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dfe8ed')
        ax.axvline(0,color=INK,lw=1.3)
        extent=[-15,15]
        for k,(target,label) in enumerate(targets):
            rows=data[(data.season==season)&(data.target==target)]
            values=rows.pivot(index='model',columns='batch',values='wis')
            delta=100*(values/values.loc['matched']-1)
            if k%2==0:
                ax.axhspan(k*5-.6,k*5+3.6,color='#e8eff4',alpha=.52,zorder=-2)
            if col==0:
                ax.text(-.60,k*5+1.5,label,transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=11.5,weight='bold')
            for i,(method,desc) in enumerate(METHODS.items()):
                y=k*5+i
                if col==0:
                    ax.text(-.03,y,desc,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=10.5,color=MUTED)
                a,b=delta.loc[method,['first','repeat']]
                if np.isfinite(a):
                    ax.plot([a,b],[y-.10,y+.10],color='#92a7b8',lw=1.6)
                    ax.scatter(a,y-.10,s=51,facecolors='white',edgecolors=FIRST,linewidth=1.8,zorder=3)
                    extent.append(a)
                ax.scatter(b,y+.10,marker='D',s=40,color=SECOND,zorder=4)
                extent.append(b)
        ax.set_xlim(min(extent)-2,max(extent)+2)
    fig.text(.042,.195,'Forecasts and evaluation',weight='bold',fontsize=13)
    lines=[
        'Original draws are four-week forecasts. The 50/50 weekly method averages model and benchmark quantiles every week while preserving draw identity.',
        'Full and half shifts use benchmark or 50/50 quantiles in week 0, then add that draw’s week 0 correction to all weeks, subject to forecast bounds.',
        'Flu used a holiday MLP with nearby states, an ordered state summary and a one-week ED delay in half the training examples. RSV used a GRU with nearby states.',
        'COVID used a GRU with national trends, six-week summaries and trajectory and peak losses. Each fit learned signed changes from its own disease histories.',
        'Models trained on simulated preliminary histories and revised labels for four recent and four future weeks. The RSV admission series began in November 2024.',
        'Training covered 2022–23 through 2025–26 excluding each evaluation season. States and DC used Wednesday T−0 reports with revised fills. Both seasons informed design.',
        'The fixed flu benchmark averaged B7 and the holiday network. RSV and COVID used four and six neural models, averaged with seven-leaf trees for ED shares only.',
        'Each point averages two learning rates. Each rate pooled eight seeds, except the fresh COVID comparison with three. These repeats measure sensitivity to training seeds.']
    for k,line in enumerate(lines):
        fig.text(.042,.173-.019*k,line,color=MUTED,fontsize=10.1)
    fig.savefig(OUT/'fresh-seeds.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    collect('horizons')
    draw(collect('comparison'))

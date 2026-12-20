"""Summarize the common eight-seed comparison and show the same members across adjustments."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

OUT = Path('output/resp-20261218')
ROOT = Path('data/experiments/rp18-projections')
RECIPES = {'flu':'mlp-256-ordered', 'rsv':'gru-acceleration-neighbors', 'covid':'gru-prefix-both'}
NAMES = {'flu':'Flu', 'rsv':'RSV', 'covid':'COVID'}
METHODS = {'native':'Original draws', 'early':'First two weeks', 'half':'50/50 weekly',
           'shift':'Shift whole path', 'matched':'Fixed weekly'}
INK, MUTED = '#173244', '#415b6f'
plt.rcParams.update({'font.family':'DejaVu Sans', 'text.color':INK, 'axes.labelcolor':INK,
                     'axes.titlecolor':INK, 'xtick.color':MUTED, 'ytick.color':MUTED})


def notes(fig, season, y, gap):
    train = '2022–23 through 2024–25' if season=='2025-2026' else '2022–23, 2023–24 and 2025–26'
    lines = [
        f'Training used {train} with simulated preliminary histories. RSV admission labels begin November 2024.',
        'Networks learned four revised recent and four future weeks. Evaluation used Wednesday T−0 reports with revised fills. Both seasons informed model design.',
        'Flu used a holiday MLP with nearby states, an ordered state summary and extra ED delays during training. RSV used a GRU with nearby states.',
        'COVID used a GRU with national trends, six-week summaries and added trajectory and peak losses. All three learned signed weekly changes.',
        'Fixed weekly quantiles came from equal shares of B7 and the holiday network for flu, and four RSV or six COVID neural models for admissions.',
        'RSV and COVID emergency department (ED) shares averaged each neural ensemble with seven-leaf trees. Adjustments reused the same draws without refitting.']
    for i, line in enumerate(lines):
        fig.text(.042, y-i*gap, line, fontsize=10.3, color=MUTED)


def aggregate(suffix):
    frames = []
    for disease, recipe in RECIPES.items():
        data = pd.read_csv(OUT/f'rp18-{disease}-architecture-{suffix}.csv')
        rows = data[data.recipe.isin(['base.'+recipe, 'slow.'+recipe])]
        keys = ['season','target','model'] + (['horizon'] if suffix=='horizons' else [])
        groups = rows.groupby(keys)
        assert (groups.recipe.nunique()==2).all() and (groups.size()==2).all()
        assert (groups.tasks.nunique()==1).all()
        frames.append(groups.mean(numeric_only=True).reset_index().assign(disease=disease, recipe=recipe))
    result = pd.concat(frames, ignore_index=True)
    assert len(result)==(240 if suffix=='horizons' else 60)
    result.to_csv(OUT/f'paired-{suffix}.csv', index=False)
    return result


def scorecard(overall, weekly, season):
    metrics = ['wis','w0','w1','w2','w3','logwis','coverage90','peak_wis','peak_week_rps','reversal_brier']
    labels = ['All weeks\nWIS','Week 0\nWIS','Week 1\nWIS','Week 2\nWIS','Week 3\nWIS','Log\nWIS','90% interval\ncoverage','Peak size\nWIS','Peak week\nRPS','Reversal\nBrier']
    index = ['target','model']
    h = weekly[weekly.season==season].pivot(index=index,columns='horizon',values='wis').add_prefix('w')
    data = overall[overall.season==season].set_index(index).join(h)
    fig = plt.figure(figsize=(15.2,17.6), facecolor='white')
    forward = season=='2025-2026'
    name = '2025–26 forward replay' if forward else '2024–25 retrospective replay with later training data'
    fig.text(.042,.965,name,fontsize=22,weight='bold')
    fig.text(.042,.941,'States and DC    /    Lower scores are better. Coverage should be near 90%.    /    Admission counts and ED percentage points',fontsize=12.5)
    fig.text(.042,.921,'Cells show scores. Teal means better than fixed weekly quantiles, orange worse. Color saturates at 15% change. Coverage is unshaded.',fontsize=11,color=MUTED)
    cmap = LinearSegmentedColormap.from_list('comparison',['#8acdc1','#f7f9fa','#f8bf9b'])
    for d, disease in enumerate(RECIPES):
        for c, (target, unit) in enumerate([(f'nhsn_{disease}_admissions','admissions'),(f'nssp_{disease}_proportion','ED share')]):
            k = 2*d+c
            values = data.loc[target].loc[list(METHODS),metrics]
            rel = 100*(values/values.loc['matched']-1)
            rel['coverage90'] = 0.
            top = .863-k*.109
            ax = fig.add_axes([.192,top-.090,.775,.090])
            ax.imshow(rel.fillna(0),vmin=-15,vmax=15,cmap=cmap,aspect='auto')
            ax.set_yticks(range(len(METHODS)),METHODS.values(),fontsize=11)
            if k==0:
                ax.set_xticks(range(len(labels)),labels,fontsize=10.6,weight='bold')
                ax.xaxis.tick_top()
            else:
                ax.set_xticks([])
            ax.tick_params(length=0,pad=7)
            ax.spines[:].set_visible(False)
            fig.text(.042,top+.004,NAMES[disease]+' '+unit,fontsize=12.3,weight='bold')
            for j in range(1,len(metrics)):
                ax.axvline(j-.5,color='white',lw=3 if j in (1,5,7) else 1)
            for i, row in enumerate(values.to_numpy()):
                for j,v in enumerate(row):
                    if np.isnan(v):
                        text = '—'
                    elif j==6:
                        text = f'{v:.1%}'
                    else:
                        digits = 3 if j in (5,8,9) else (4 if c else 2)
                        text = f'{v:.{digits}f}'
                    ax.text(j,i,text,ha='center',va='center',fontsize=10.7,weight='bold' if i==4 else 'normal')
    fig.text(.042,.205,'How to read the comparisons',fontsize=13,weight='bold')
    for i,line in enumerate([
        'Each row averages scores from two learning rates, each pooling 4,096 draws across eight seeds. Weekly and peak size WIS measure distributional error.',
        'First two weeks uses 100%, 50%, 0%, 0% benchmark weight by week. The 50/50 method averages quantiles in every week. Fixed weekly uses 100% throughout.',
        'Each method preserves draw identity. Shifting adds each draw’s week 0 benchmark correction to every week, clipping at the forecast bounds.',
        'Peak week uses ranked probability score (RPS). The reversal Brier score measures the chance of a decline between forecast fortnights after a reported rise.',
        'Both changes require at least 10% and at least 5 admissions or 0.05 ED percentage points between two-week means. Log WIS uses log(1 + admissions).']):
        fig.text(.042,.186-i*.0155,line,fontsize=10.3,color=MUTED)
    notes(fig,season,.100,.015)
    fig.savefig(OUT/f'weekly-and-trajectory-scores-{season}.png',dpi=155)
    plt.close(fig)


def examples():
    season='2025-2026'
    fig, axes = plt.subplots(3,3,figsize=(14.8,12.5),sharey='row')
    fig.subplots_adjust(left=.158,right=.964,bottom=.268,top=.834,hspace=.31,wspace=.10)
    fig.text(.042,.951,'North Carolina admissions after a reported rise',fontsize=22,weight='bold')
    fig.text(.042,.917,'2025–26 forward replay    /    The same eight sample paths in each column    /    Black dots show revised admissions',fontsize=12.7)
    fig.text(.042,.887,'Shading spans the 10th to 90th percentiles of 128 saved draws. The thick colored line is their median. Each row shares a vertical scale.',fontsize=11,color=MUTED)
    for r,(disease,recipe) in enumerate(RECIPES.items()):
        file = ROOT/f'rp18-{disease}-architecture'/('base.'+recipe)/season/'examples.npz'
        with np.load(file) as z:
            j=list(z['locations']).index('NC')
            eligible=np.flatnonzero(z['rise'][:,0,j] & z['mask'][:,:,:,j].all(axis=(1,2)))
            i=eligible[len(eligible)//2]
            dates=pd.to_datetime(z['dates'][i])
            truth=z['truth'][i,:,0,j]
            np.testing.assert_array_equal(z['seeds'],np.arange(752,760))
            print(disease,dates[0],len(eligible),'eligible dates')
            for col,(model,color) in enumerate([('native','#265996'),('shift','#087d70'),('matched','#b85d25')]):
                ax=axes[r,col]
                x=z[model][i,:,:,0,j]
                assert x.shape==(128,4)
                lo,med,hi=np.quantile(x,[.1,.5,.9],axis=0)
                ax.fill_between(range(4),lo,hi,color=color,alpha=.12)
                ax.plot(x[:8].T,color=color,lw=1.05,alpha=.48)
                ax.plot(med,color=color,lw=2.7)
                ax.plot(truth,'o--',color='#14191e',ms=5.5,lw=1.6)
                ax.set_xticks(range(4),dates.strftime('%b %d'))
                ax.set_axisbelow(True)
                ax.grid(axis='y',color='#e5ecf1')
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0,pad=6)
                if r==0:
                    ax.set_title(METHODS[model],fontsize=14,weight='bold',color=color,pad=13)
                if col==0:
                    ax.set_ylabel(NAMES[disease]+'\nadmissions',rotation=0,ha='right',va='center',labelpad=15,fontsize=12,weight='bold')
            axes[r,0].set_ylim(bottom=0)
    fig.text(.042,.211,'Example selection and training',fontsize=13,weight='bold')
    fig.text(.042,.187,'The middle eligible date (later of two) required complete labels and a rise of at least 10% and 5 admissions between two-week means.',fontsize=9.4,color=MUTED)
    fig.text(.042,.165,'Eight seeds at learning rate 0.0005. A shift adds each draw’s week 0 correction across all weeks. Fixed weekly matches each week separately.',fontsize=9.6,color=MUTED)
    notes(fig,season,.133,.019)
    fig.savefig(OUT/'north-carolina-trajectories.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    overall,weekly=aggregate('comparison'),aggregate('horizons')
    for season in ('2025-2026','2024-2025'):
        scorecard(overall,weekly,season)
    examples()

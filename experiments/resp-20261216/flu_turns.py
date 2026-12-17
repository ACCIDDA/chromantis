"""Compare signed-change training and weekly noise for matched four-week flu paths."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from issue_uncertainty import compare, OUT

CACHE = Path('data/experiments/rp16-flu-changes/trajectories')
NAMES = ['base.shared.change0','base.shared.change2','base.weekly.change0','base.weekly.change2']


def uncertainty():
    data = pd.concat(pd.read_csv(CACHE/f'{name}.csv.gz') for name in NAMES)
    data = data[data.kind=='intact'].rename(columns={'name':'model'})
    keys = ['target','inputs','season','ref','location']
    assert not data.duplicated(keys+['model']).any() and data.groupby(keys).size().eq(len(NAMES)).all()
    assert data.groupby(keys).interior_actual.nunique().eq(1).all()
    results = []
    for (target,inputs,season),g in data.groupby(keys[:3]):
        by = g.groupby(['ref','model'])
        for metric in ['peak_week_rps','interior_brier','peak_wis','total_wis','later_brier']:
            if g[metric].notna().all():
                weekly = by[metric].mean().to_frame().assign(n=by.size()).reset_index()
                results.extend(compare(weekly,[(NAMES[-1],m) for m in NAMES[:-1]],metric,
                                       season=season,inputs=inputs,target=target))
    tab = pd.DataFrame(results)
    tab.to_csv(OUT/'flu-turns-uncertainty.csv',index=False)
    print(tab[(tab.inputs=='archived') & (tab.target=='nhsn_flu_admissions') & (tab.baseline==NAMES[0])][
        ['season','metric','n','change_pct','omit4_min','omit4_max','block_p05','block_p95']].round(2).to_string(index=False))


def plot():
    d = pd.read_csv(OUT/'flu-changes-trajectories.csv')
    paths = d.query("target=='nhsn_flu_admissions' and inputs=='archived' and kind=='intact'")
    scores = pd.read_csv(OUT/'rp16-flu-changes-paired.csv')
    weekly = scores.query("target=='nhsn_flu_admissions' and inputs=='archived' and kind=='mixture' and group=='states'")
    paired = paths.merge(weekly[['season','name','wis']],on=['season','name'],validate='1:1')
    fig,axes = plt.subplots(1,2,figsize=(10.6,5.6))
    fig.subplots_adjust(left=.19,right=.98,top=.74,bottom=.44,wspace=.18)
    fig.text(.045,.918,'Flu admissions  /  Which paths capture a mid-window peak?',weight='bold',fontsize=16)
    fig.text(.045,.856,'A peak counts when week 1 or 2 exceeds both weeks 0 and 3. Bars show the mean forecast probability. The line shows the observed frequency.',fontsize=9)
    for k,(ax,(season,part)) in enumerate(zip(axes,paired.groupby('season'))):
        by = part.set_index('name').loc[NAMES]
        obs = by.interior_actual.iloc[0]*100
        ax.barh(range(4),100*by.interior_prob,color=['#78939b','#78939b','#78939b','#067568'],height=.61)
        for i,v in enumerate(100*by.interior_prob):
            ax.text(v-.6 if v>=7 else v+.6,i,f'{v:.1f}%',va='center',fontsize=9,ha='right' if v>=7 else 'left',color='white' if v>=7 else 'black')
        ax.axvline(obs,color='#bf4a1d',lw=1.8)
        ax.set_title(f'{season[:4]}–{season[-2:]}    ·    Observed {obs:.1f}%    ·    {int(by.n.iloc[0]):,} windows',fontsize=10,pad=9)
        ax.set_yticks(range(4),['Original model','Change loss only','Weekly noise only','Both changes'] if k==0 else [])
        ax.set_ylim(3.55,-.55)
        ax.set_xlim(0,45)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        for j,(field,label) in enumerate([('peak_week_rps','Peak timing score'),('peak_wis','Peak size WIS'),('wis','Weekly WIS')]):
            a,b=by[field].iloc[[0,-1]]
            ax.text(.0,-.15-.13*j,label,transform=ax.transAxes,fontsize=9)
            ax.text(.99,-.15-.13*j,f'{a:.3f}  →  {b:.3f}     ({100*(b/a-1):+.1f}%)',transform=ax.transAxes,
                    fontsize=9,ha='right',color='#067568' if b<a else '#a74117')
    fig.text(.045,.245,'Scores compare the original model with both changes. Lower is better. Timing uses ranked probability score.',fontsize=10,weight='bold')
    fig.text(.045,.18,'Eight fits per holiday MLP, learning rate 0.0005. Both changes add independent weekly variation and a loss on signed changes\nbetween forecast weeks. Each model used simulated preliminary inputs and revised admissions and ED labels for four recent and four\nfuture weeks. Training used the other three seasons from 2022–23 through 2025–26. Evaluation used archived Wednesday inputs with\ngaps left missing for states and DC. Peak metrics require all four outcomes. Weekly WIS uses every available outcome.',fontsize=9,va='top',linespacing=1.4)
    fig.savefig(OUT/'flu-turns.png',dpi=165)


if __name__=='__main__':
    uncertainty()
    plot()

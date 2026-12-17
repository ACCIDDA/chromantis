"""Export matched admission and ED paths, including a December surge the weekly models missed."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path('output/resp-20261216')
ROOT = Path('data/experiments/rp16-flu-confirm/rises')


def examples(season):
    with np.load(ROOT/f'{season}-archived-base'/'examples.npz') as f:
        i = np.flatnonzero(pd.DatetimeIndex(f['dates'][:,0]).month==12)[1]
        days = pd.DatetimeIndex(f['dates'][i])
        assert f['mask'][i].all() and f['templates'][1]=='base.weekly.change2'
        m,h,l = np.indices((128,4,len(f['locations']))).reshape(3,-1)
        members = f['member'][m]
        x,y = f['trend'][i],f['truth'][i]
        assert (x[:,:,0]==np.floor(x[:,:,0])).all()
        gaps = (f['age'][i]!=0).any(0)
        return pd.DataFrame(dict(issue=(days[0]-pd.Timedelta(days=3)).date(),week_end=days[h].date,
            horizon=h,location=f['locations'][l],member=members,path_seed=f['seeds'][members//512],
            weekly_quantiles=np.where(gaps[l],'change trees','B7 and holiday mean'),
            sampled_admissions=x[m,h,0,l].astype(int),sampled_ed_percent=x[m,h,1,l]*100,
            observed_admissions=y[h,0,l].astype(int),observed_ed_percent=y[h,1,l]*100))


def main():
    all_paths = pd.concat([examples(s) for s in ('2024-2025','2025-2026')])
    assert not all_paths.duplicated(['issue','location','member','horizon']).any()
    assert all_paths.groupby(['issue','member']).size().eq(52*4).all()
    all_paths.to_csv(OUT/'flu-december-members.csv.gz',index=False,float_format='%.8g')
    d = all_paths[all_paths.issue==all_paths.issue.max()]
    fig,axes = plt.subplots(2,2,figsize=(11,8))
    fig.subplots_adjust(left=.092,right=.964,top=.795,bottom=.235,hspace=.36,wspace=.24)
    fig.text(.05,.937,'Flu trajectories  /  A December surge the forecasts missed',fontsize=17,weight='bold')
    fig.text(.05,.889,'December 10, 2025 replay. The same 16 draws appear in each panel. Black dots show revised observations.',fontsize=10.5)
    colors = ['#006257','#e38132','#7442a2','#245094']
    for col,(loc,label) in enumerate([('CA','California'),('NC','North Carolina')]):
        a = d[d.location==loc]
        assert a.weekly_quantiles.eq('B7 and holiday mean').all()
        for row,(key,unit) in enumerate([('admissions','Weekly admissions'),('ed_percent','Flu share of ED visits (%)')]):
            ax = axes[row,col]
            for j,(_,s) in enumerate(a.groupby('member',sort=False)):
                if j==16:
                    break
                ax.plot(s.horizon,s['sampled_'+key],color=colors[j] if j<4 else '#7fa0b4',
                        lw=1.65 if j<4 else 1.,alpha=.88 if j<4 else .45,zorder=2 if j<4 else 1)
            obs = a.drop_duplicates('horizon')
            ax.plot(obs.horizon,obs['observed_'+key],marker='o',ms=4.5,color='#161d28',lw=2.4,zorder=3)
            ax.set_xticks(range(4),pd.to_datetime(obs.week_end).dt.strftime('%b %d'))
            ax.set_ylim(bottom=0)
            ax.set_ylabel(unit,fontsize=10)
            if not row:
                ax.set_title(label,fontsize=13,weight='bold',pad=10)
            ax.grid(axis='y',alpha=.2)
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.spines[:].set_visible(False)
    fig.text(.05,.155,'Four highlighted colors track individual draws across states, targets and weeks. The 4,096 draws match the weekly quantiles of the equal B7\n'
        'and holiday network blend in both states. A holiday network with weekly variation and a loss on changes supplies the ranks, partially smoothed\n'
        'toward each member’s trend. Fits used 2022–23 through 2024–25 simulated preliminary reports and revised admissions and ED labels. Archived\n'
        'Wednesday inputs retain gaps. These examples illustrate the range of errors, with calibration evaluated over all states and dates.',
        va='top',fontsize=9.2,linespacing=1.4)
    fig.savefig(OUT/'flu-december-members.png',dpi=165)


if __name__=='__main__':
    main()

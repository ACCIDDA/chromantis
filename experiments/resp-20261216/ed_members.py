"""Show changes to the same flu ED trajectories before and during a December surge."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

OUT = Path('output/resp-20261216')
ROOT = Path('data/experiments/rp16-ed-level')


def collect(season):
    with np.load(ROOT/f'{season}-archived'/'examples.npz') as f:
        i = np.flatnonzero(pd.DatetimeIndex(f['dates'][:,0]).month==12)[1]
        days = pd.DatetimeIndex(f['dates'][i])
        assert f['mask'][i].all()
        m,h,l = np.indices((128,4,len(f['locations']))).reshape(3,-1)
        data = dict(issue=(days[0]-pd.Timedelta(days=3)).date(),week_end=days[h].date,
                    location=f['locations'][l],ed_lag_weeks=f['age'][i,1,l],member=f['member'][m],
                    observed_ed_percent=100*f['truth'][i,h,1,l])
        for model in ('half','mix','shift','shift_late'):
            data[model+'_ed_percent'] = 100*f[model][i,m,h,1,l]
        data['sampled_admissions'] = f['half'][i,m,h,0,l].astype(int)
        return pd.DataFrame(data)


def main():
    d = pd.concat([collect(s) for s in ['2024-2025','2025-2026']])
    assert d.groupby(['issue','member']).size().eq(52*4).all()
    d.to_csv(OUT/'flu-ed-december.csv.gz',index=False,float_format='%.8g')
    fig,axes = plt.subplots(2,3,figsize=(13.6,8),sharey='row')
    fig.subplots_adjust(left=.085,right=.975,top=.79,bottom=.25,hspace=.41,wspace=.13)
    fig.text(.045,.931,'North Carolina  /  What changes when trees adjust a neural forecast?',fontsize=17,weight='bold')
    fig.text(.045,.879,'Flu share of ED visits (%). Black dots are revised observations. Colors track the same four draws across each row.',fontsize=11)
    colors = ['#066a65','#cb5421','#3b61ae','#79409f']
    for row,(day,g) in enumerate(d[d.location=='NC'].groupby('issue')):
        lag = g.ed_lag_weeks.unique().item()
        assert lag==1-row
        for col,(k,label) in enumerate([('half','Neural blend'),('mix','Half weight on trees'),('shift','One shift across weeks')]):
            ax = axes[row,col]
            for j,(_,v) in enumerate(g.groupby('member',sort=False)):
                if j==16:
                    break
                ax.plot(range(4),v[k+'_ed_percent'],color=colors[j] if j<4 else '#acbac9',
                        lw=1.7 if j<4 else .93,alpha=.95 if j<4 else .6,zorder=2 if j<4 else 1)
            obs = g.drop_duplicates('week_end')
            ax.plot(range(4),obs.observed_ed_percent,color='#101924',lw=2.2,marker='o',ms=4.5,zorder=4)
            ax.set_xticks(range(4),pd.to_datetime(obs.week_end).dt.strftime('%b %d'))
            if row==0:
                ax.set_title(label,fontsize=12.5,weight='bold',pad=12)
            if col==0:
                ax.set_ylabel(day.strftime('%b %d, %Y')+'\n'+('One week late' if lag else 'Current ED reports'),fontsize=10)
            ax.grid(axis='y',alpha=.2)
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.spines[:].set_visible(False)
        axes[row,0].set_ylim(bottom=0)
    fig.text(.045,.162,
        'Each panel shows 16 of 4,096 draws. Left shows the equal B7 and exact-date holiday blend. Center averages those weekly quantiles with pooled boosted trees.\n'
        'Right adds the average difference between the two sets of weekly medians to each original path, clipping ED shares to 0–25%. The proposed reporting rule uses\n'
        'the right panel when the newest ED report is missing and the center panel otherwise. Neither adjustment captures the December 2025 surge well.\n'
        'Training used simulated preliminary histories and revised flu admissions and ED labels in the other three seasons of 2022–23 through 2025–26. Replays used\n'
        'archived Wednesday reports with gaps left missing. The 2024 example includes a later training season. The 2025 example uses only earlier seasons.',
        va='top',fontsize=9.4,linespacing=1.45)
    fig.savefig(OUT/'flu-ed-december.png',dpi=165)


if __name__=='__main__':
    main()

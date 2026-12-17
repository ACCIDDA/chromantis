"""Export the California paths for the second Saturday of December in both held-out seasons."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('data/experiments/rp16-path-ranks')
OUT = Path('output/resp-20261216')


def main():
    fig,axes = plt.subplots(2,2,figsize=(10,7.6),sharey='row')
    fig.subplots_adjust(left=.10,right=.96,bottom=.245,top=.82,hspace=.42,wspace=.10)
    fig.text(.055,.93,'California  /  Four-week flu admission paths',fontsize=17,weight='bold')
    fig.text(.055,.885,'Each thin line is one complete draw. Black shows observed admissions. Each panel shows 16 of 4,096 draws.',fontsize=10)
    rows = []
    for r,season in enumerate(['2024-2025','2025-2026']):
        for c,name in enumerate(['existing','base.weekly.change2']):
            label = ['Original holiday model','Weekly noise and change loss'][c]
            with np.load(ROOT/f'{season}-archived-{name}-sample.npz') as f:
                i = np.flatnonzero(pd.DatetimeIndex(f['dates'][:,0]).month==12)[1]
                j = list(f['locations']).index('CA')
                assert f['mask'][i,:,0,j].all()
                days = pd.DatetimeIndex(f['dates'][i])
                y = f['truth'][i,:,0,j]
                x = f['gaps'][i,:,:,0,j]
                source = 'holiday network' if (f['age'][i,:,j]==0).all() else 'pooled trees'
                ref = days[0]-pd.Timedelta(days=3)
                for k,member in enumerate(f['member']):
                    for h,day in enumerate(days):
                        rows.append(dict(issue=ref.date(),location='CA',weekly_source=source,path_model=label,
                                         member=int(member),shown=k<16,horizon=h,week_end=day.date(),
                                         sampled_admissions=int(x[k,h]),observed=int(y[h])))
            ax = axes[r,c]
            ax.plot(range(4),x[:16].T,color=['#34789b','#007769'][c],lw=1.2,alpha=.54)
            ax.plot(range(4),y,color='#1f2328',marker='o',lw=2.3,ms=4)
            if c:
                ax.set_ylim(bottom=0)
            ax.grid(axis='y',alpha=.2)
            ax.set_xticks(range(4),days.strftime('%b %d'))
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.spines[:].set_visible(False)
            if not r:
                ax.set_title(label,fontsize=12,weight='bold',pad=10)
            if not c:
                ax.set_ylabel(f'{ref.year} admissions',fontsize=10)
    fig.text(.055,.16,'Forecasts issued December 11, 2024 and December 10, 2025. Weekly values came from pooled trees when a report was missing\n(2024) and the holiday network otherwise (2025). The two columns preserve all 4,096 values per week and change how they are\nlinked across weeks. The displayed subsets can differ. Both networks learned from simulated preliminary reports and revised\nadmissions and ED shares on three seasons from 2022–23 through 2025–26, holding out the season shown in each row.\nEvaluation used archived Wednesday reports with gaps left missing.',va='top',fontsize=9,linespacing=1.4)
    fig.savefig(OUT/'flu-draw-examples.png',dpi=165)
    pd.DataFrame(rows).to_csv(OUT/'flu-draw-examples.csv',index=False)


if __name__=='__main__':
    main()

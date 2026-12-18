"""Diagnose the current-week admission overshoot before evaluating scaled training waves."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from covid_scale import OUT, SOURCE, reference


def main():
    season = '2025-2026'
    with np.load(reference('covid',season,'archived')) as f, np.load(
            SOURCE/f'covid-{season}/archived-weekly.npz') as q:
        dates = pd.DatetimeIndex(f['dates'][:,0])
        take = dates>='2026-04-04'
        dates = dates[take]
        assert len(dates)==18 and f['locations'][-1]=='US'
        assert f['mask'][take,0,0,:-1].all() and (f['age'][take,0,:-1]==0).all()
        data = {'Revised observations':f['truth'][take,0,0,:-1]}
        for key,label in [('parent','Six-model ensemble'),('change-7','Trees'),('outages-7','Trees trained with gaps')]:
            data[label] = q[key][11,take,0,0,:-1]
    colors = ['#142f42','#127c74','#a16008','#b23254']
    fig,ax = plt.subplots(figsize=(11,6.6))
    fig.subplots_adjust(left=.075,right=.737,bottom=.29,top=.78)
    fig.text(.065,.91,'COVID admissions  /  Overshooting a low summer',fontsize=18,weight='bold',color=colors[0])
    fig.text(.065,.845,'Mean across 50 states and DC of current-week median forecasts and revised counts, April–August 2026',fontsize=11)
    for j,((label,v),color) in enumerate(zip(data.items(),colors)):
        m = v.mean(1)
        print(label,v.shape,v.mean())
        ax.plot(dates,m,color=color,lw=2.5,ls='--' if j==1 else '-',marker='o' if j==0 else None,
                ms=4,zorder=4-j)
        ax.text(1.02,m[-1]+[2,-2,0,0][j],label,transform=ax.get_yaxis_transform(),
                va='center',color=color,weight='bold',fontsize=10.5)
    ax.set_xticks(dates[::3],dates[::3].strftime('%b %-d'))
    ax.set(xlim=(dates[0],dates[-1]),ylim=(0,92),yticks=range(0,91,15))
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#dce5e8')
    ax.tick_params(length=0,pad=7)
    fig.text(.065,.18,
        'All models learned revised admissions and ED shares from 2022–23 through 2024–25. The pooled seven-leaf trees learned changes from\n'
        'simulated preliminary reports. The red series hid recent reports nationwide in 25% of training examples. The ensemble used five models trained\n'
        'with simulated preliminary inputs and one with revised histories. Evaluation used archived Wednesday reports with gaps left missing. All 918\n'
        'state and DC forecasts had a current admission report. This window was selected after reviewing errors.',
        va='top',fontsize=9.7,linespacing=1.45)
    fig.savefig(OUT/'covid-low-summer.png',dpi=165)


if __name__=='__main__':
    main()

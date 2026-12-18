"""Show and export intact draws after the largest reported NC rise in each test season."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fall import OUT
from strict import reference

ROOT = Path('data/experiments/rp16-covid-turns/rises')


def main():
    fig,axes = plt.subplots(2,2,figsize=(11,8),sharey='row')
    fig.subplots_adjust(left=.095,right=.965,bottom=.235,top=.79,hspace=.46,wspace=.08)
    fig.text(.05,.935,'North Carolina   /   Four weeks of COVID admissions',weight='bold',fontsize=18)
    fig.text(.05,.89,'The same 20 sample IDs appear in each column. Both sets of 4,096 draws have identical forecasts at all 23 weekly quantiles.',fontsize=11)
    rows = []
    for r,season in enumerate(('2024-2025','2025-2026')):
        with np.load(ROOT/f'{season}-archived-base'/'examples.npz') as z, np.load(reference('covid',season)) as f:
            for key in ('dates','truth','targets','locations','mask'):
                np.testing.assert_array_equal(z[key],f[key])
            nc = list(z['locations']).index('NC')
            rise = np.where(z['age'][:,0,nc]==0,z['past'][:,0,nc],np.nan)
            i = np.nanargmax(rise)
            assert z['mask'][i,:,0,nc].all()
            days = pd.DatetimeIndex(z['dates'][i])
            issue = (days[0]-pd.Timedelta(days=3)).date()
            obs = z['truth'][i,:,0,nc]
            med = f['covid'][11,i,:,0,nc]
            loc,ids = z['locations'],z['member']
            x,y = z['usual'][i],z['random_trend'][i]
            np.testing.assert_array_equal(x[:,:,1],y[:,:,1])
            assert x.shape==y.shape==(128,4,2,52)
            frame = pd.MultiIndex.from_product([ids,days,loc],names=['member','week_end','location']).to_frame(index=False)
            rows.append(frame.assign(issue=issue,shown=(frame.location=='NC')&frame.member.isin(ids[:20]),
                                     smooth_admissions=x[:,:,0].astype(int).ravel(),
                                     adjusted_admissions=y[:,:,0].astype(int).ravel(),
                                     ed_fraction=x[:,:,1].ravel()))
        for c,(draws,title) in enumerate(((x,'Smooth growth'),(y,'Weekly fluctuations and uncertain trend'))):
            ax = axes[r,c]
            curves = draws[:20,:,0,nc].T
            ax.plot(days,curves[:,3:],color='#4686a2',lw=1.15,alpha=.32)
            for k,color in enumerate(('#045b70','#159683','#9465bf')):
                ax.plot(days,curves[:,k],lw=1.7,color=color)
            ax.plot(days,med,color='#c45417',ls='--',lw=2.3,label='Weekly median')
            ax.plot(days,obs,color='#192331',marker='o',ms=5,lw=2.5,label='Revised admissions')
            ax.set_xticks(days,days.strftime('%b %d'))
            ax.tick_params(length=0,pad=6,labelsize=10)
            ax.grid(axis='y',alpha=.2)
            ax.spines[:].set_visible(False)
            if not c:
                ax.set_ylabel(f'Issued {issue:%b %d, %Y}\nAdmissions')
            else:
                ax.set_ylim(bottom=0)
            if not r:
                ax.set_title(title,fontsize=13,weight='bold',pad=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.175),frameon=False,ncol=2)
    fig.text(.05,.125,'Each row uses the largest two-week increase visible in current North Carolina reports on an archived Wednesday.\n'
             'The national-context GRU learned from simulated preliminary histories and revised admission and ED labels in the other\n'
             'three seasons of 2022–23 through 2025–26. Both columns use the six-model ensemble’s weekly admission forecasts.\n'
             'Only the way sampled admissions are linked over time changes. The examples use eight fits at learning rate 0.0005.',
             fontsize=9.5,linespacing=1.4,va='top')
    fig.savefig(OUT/'covid-trajectory-members.png',dpi=165)
    pd.concat(rows).to_csv(OUT/'covid-trajectory-members.csv.gz',index=False)


if __name__=='__main__':
    main()

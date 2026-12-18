"""Two adjacent holiday weeks share a baseline. Test their levels together.

If the underlying log trend is linear for four weeks, the first curvature
is the first offset minus half the second, and conversely. Ordinary winter
turns violate that assumption. Retain half of the implied offsets and check
sensitivity to each winter, size and date. This is retrospective.
"""
import numpy as np
import pandas as pd

from christmas import curvature, saturday, transform
from fall import OUT, scores
from flu_floor import lift, rising
from flu_release import forecasts
from refit import path_scores
from shortlist import FRESH, ROOT
from seasons import PROBLEM


def levels(delta):
    return np.linalg.solve([[1.,-.5],[-.5,1.]],delta)


def apply(q,dates,season,offsets,shift=0):
    ratio = np.ones((*dates.shape,2,1))
    for i,v in enumerate(offsets):
        ratio[dates==saturday(season[:4])+7*(i+shift)] = np.exp(v)[:,None]
    return transform(q,ratio)


def candidates(f,q,season):
    raised = lift(q,rising(f,season))
    delta = curvature()
    # The pilot favored a narrower ED pulse. Retain the common estimate as a check.
    half = .5*levels(delta)
    split = np.column_stack([half[:,0],delta[:,1]])
    return dict(lift20=raised,holiday_levels=apply(raised,f['dates'],season,half),
                holiday_split=apply(raised,f['dates'],season,split))


def evaluate():
    from compact_paths import compact
    delta = curvature()
    half = .5*levels(delta)
    options = dict(unchanged=(0*delta,0),direct=(delta*[.5,1.],0),half=(half,0),
                   quarter=(.5*half,0),full=(2*half,0),earlier=(half,-1),later=(half,1))
    for yr in (2022,2023):
        options[str(yr)] = (.5*levels(curvature((yr,))),0)
    rows,paths = [],[]
    for season in PROBLEM.folds:
        for rate in ('base','slow'):
            f,m = forecasts(season,'archived',rate,FRESH['flu'])
            a = candidates(f,m['current_ed'],season)
            week = (f['dates']-saturday(season[:4])).astype(int)//7
            use = ((week>=-1)&(week<=2)).any(1)
            assert use.sum()==7 and f['mask'][use].all() and f['locations'][-1]=='US'
            g = {k:f[k][use] for k in ['dates','truth','mask','past']}
            g.update(targets=f['targets'],locations=f['locations'])
            folder = ROOT/FRESH['flu']/'rises'/f'{season}-archived-{rate}'
            with np.load(folder/'examples.npz') as z:
                for k in ('dates','locations','targets','mask','past','truth'):
                    np.testing.assert_array_equal(f[k],z[k])
                x = z['ed_paths'][use]
            for model,(coeff,shift) in options.items():
                q = apply(a['lift20'][:,use],g['dates'],season,coeff,shift)
                if model in ('direct','half'):
                    c = int(model=='direct')
                    np.testing.assert_array_equal(q[:,:,:,c],a['holiday_split'][:,use][:,:,:,c])
                if model=='half':
                    np.testing.assert_array_equal(q,a['holiday_levels'][:,use])
                info = dict(season=season,rate=rate,model=model)
                draws = compact(x,q)
                d = path_scores(draws,g,info)
                d['week'] = (pd.to_datetime(d.ref)-pd.Timestamp(saturday(season[:4]))).dt.days//7
                paths.append(d[d.location!='US'])
                i,h = np.nonzero((week[use]>=-1)&(week[use]<=2))
                assert len(i)==16
                for c,target in enumerate(g['targets']):
                    y = g['truth'][i,h,c,:-1]
                    r = scores(q[:,i,h,c,:-1].reshape(len(q),-1).T,y.ravel(),c==0)
                    rows.append(r.assign(**info,target=target,week=week[use][i,h].repeat(51),
                        ref=g['dates'][i,0].repeat(51),h=h.repeat(51)))
    keys = ['target','season','rate','model','week','ref']
    by = pd.concat(rows).groupby(keys+['h'])
    assert by.size().eq(51).all()
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'holiday-levels-weeks.csv')
    by = pd.concat(paths).groupby(keys)
    assert by.size().eq(51).all()
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'holiday-levels-paths.csv')


def confirmation(root,cases):
    # Preserve the per-issue breakdown for leave-one-date sensitivity.
    rows = []
    for season,view,rate in cases:
        d = pd.read_csv(root/f'{season}-{view}-{rate}'/'paths.csv.gz',parse_dates=['ref'])
        weeks = (d.ref-pd.Timestamp(saturday(season[:4]))).dt.days//7
        subset = d[(d.location!='US') & weeks.between(-3,1)]
        by = subset.groupby(['target','model','ref'])
        assert by.size().eq(51).all() and subset.ref.nunique()==5
        rows.append(by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum(),
            season=season,inputs=view,rate=rate).reset_index())
    pd.concat(rows).to_csv(OUT/'holiday-levels-confirmation.csv',index=False)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    w = pd.read_csv(OUT/'holiday-levels-weeks.csv')
    p = pd.read_csv(OUT/'holiday-levels-paths.csv')
    fig,axes = plt.subplots(1,2,figsize=(13.4,8.2),sharey=True)
    fig.subplots_adjust(left=.196,right=.952,top=.764,bottom=.361,wspace=.15)
    ink = '#21374e'
    fig.text(.045,.923,'Flu   /   A holiday adjustment helped peak size more consistently than timing',
             fontsize=16.5,weight='bold',color=ink)
    fig.text(.045,.86,'Percent change in forecast error across 50 states and DC. Left of zero is better. Each pair compares the same archived Wednesdays.',fontsize=10.5)
    keys = [('wis','Weekly WIS'),('peak_wis','Peak size WIS'),('peak_week_rps','Peak week score'),
            ('large_brier','Large reversal score')]
    for i,(season,color) in enumerate(zip(PROBLEM.folds,['#126a78','#b34d1e'])):
        fig.text(.047+.126*i,.805,season.replace('-','–'),color=color,fontsize=10,weight='bold')
        for ax,(target,label,model) in zip(axes,[('nhsn_flu_admissions','Admissions','half'),('nssp_flu_proportion','ED share','direct')]):
            for j,(metric,_) in enumerate(keys):
                data = w[w.week.isin([0,1])] if j==0 else p[p.week.between(-3,1)]
                g = data[(data.season==season)&(data.target==target)]
                assert (g.n==51).all()
                mean = g.groupby('model')[metric].mean()
                change = 100*(mean[model]/mean.unchanged-1)
                y = 3-j+.126-.252*i
                ax.barh(y,change,height=.21,color=color)
                ax.text(change+(1.2 if change>=0 else -1.2),y,f'{change:+.1f}%',color=color,
                        ha='right' if change<0 else 'left',va='center',fontsize=9.3)
            if i==0:
                ax.set_title(label,loc='left',fontsize=12,color=ink,weight='bold',pad=11)
                ax.set_yticks([3,2,1,0],[k for m,k in keys])
                ax.set(xlim=(-64,25),ylim=(-.46,3.46))
                ax.set_xticks([-60,-40,-20,0,20])
                ax.xaxis.set_major_formatter(PercentFormatter(100,0))
                ax.axvline(0,color=ink,lw=.9)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0,pad=7,labelsize=9.5)
                ax.set_axisbelow(True)
                ax.grid(axis='x',color='#dee4e6',lw=.75)
    fig.text(.045,.284,
        'Weekly scores cover Christmas week and the next week at four leads (408 outcomes per winter). Path scores cover the five overlapping four-week forecasts\n'
        '(255 windows). The peak week uses ranked probability score. A large reversal requires opposite moves of at least 10% of the mean and at least five admissions\n'
        'or 0.05 percentage points. Its probability uses Brier score. We kept 128 complete network paths together and adjusted values to match each weekly distribution.\n'
        'Both forecasts use B7 and holiday networks with pooled trees and delay-trained networks for gaps. ED uses trees and networks. Both lift low admission quantiles\n'
        'during widespread rises before Christmas ends. Training used simulated preliminary reports and revised admission and ED labels in the other three seasons from\n'
        '2022–23 through 2025–26. Archive gaps stayed missing. The adjustment uses 2022 and 2023 to raise admissions by 19% and 15% and change ED by +24%\n'
        'and −2% in those two weeks. We averaged scores across two learning rates. We chose the rules after seeing both winters, so these are exploratory results.',
        va='top',fontsize=9.3,linespacing=1.49,color=ink)
    fig.savefig(OUT/'holiday-levels.png',dpi=165)


if __name__=='__main__':
    evaluate()
    plot()

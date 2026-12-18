"""Can a holiday adjustment sharpen the flu peak without moving an entire season?

Estimate how far the log level in the Christmas and following weeks sat above
the midpoint of adjacent weeks. This measures curvature, not a causal effect.
Use only 2022 and 2023 for the main adjustment in both tests. Choices of dates
and shrinkage followed inspection of both test winters. All results are exploratory.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fall import OUT, scores
from trees import PANEL, P

EARLY = (2022,2023)


def saturday(year):
    day = pd.Timestamp(f'{year}-12-25')
    return np.datetime64((day+pd.Timedelta(days=(5-day.weekday())%7)).date())


def groups(dates,h,season):
    week = (dates-saturday(season[:4])).astype('timedelta64[D]').astype(int)//7
    holiday = (week==0)|(week==1)
    nine = np.abs(week-h)<=4
    return dict(holidays=holiday,christmas=week==0,following=week==1,
                nine_issues=nine,nine_now=nine&(h==0),nine_later=nine&(h>=2),
                holidays_early=holiday&(h<2),holidays_later=holiday&(h>=2),
                january=(week>=2)&(week<=5),outside=~holiday)


def pulse(draws,fixed,info):
    """Score five overlapping flu forecasts, or nine COVID or RSV issues including delayed reports."""
    from refit import path_scores, sampled_quantiles
    season = info['season']
    disease = fixed['targets'][0].split('_')[1]
    assert disease in ('flu','covid','rsv')
    relative = disease!='flu'
    ix = groups(fixed['dates'],np.arange(4),season)['nine_issues' if relative else 'holidays'].any(1)
    assert ix.sum()==(9 if relative else 5)
    window = {k:fixed[k][ix] for k in ('dates','mask','past','truth')}
    window.update(locations=fixed['locations'],targets=fixed['targets'])
    x = draws[ix]
    scores = [path_scores(x,window,info)]
    updated = None
    if info['model'].endswith('.baseline'):
        # Apply the earlier two-winter adjustment to the identical draws.
        changed = dict(info,model=info['model'].removesuffix('baseline')+'posthoc')
        if relative:
            from rsv_holiday import offsets,change
            # Use the same archive-derived decision in the gap-filled sensitivity.
            window['age'] = fixed['age'][ix]
            revised = change(window,x.swapaxes(0,1),season,offsets(disease)).swapaxes(0,1).astype(x.dtype)
        else:
            revised = transform(x,adjustment(window['dates'],season)[:,None]).astype(x.dtype)
        scores.append(path_scores(revised,window,changed))
        updated = ix,sampled_quantiles(revised),changed
    d = pd.concat(scores,ignore_index=True)
    by = d.assign(area=np.where(d.location=='US','US','states')).groupby(
        ['season','inputs','target','model','area','ref'])
    stats = by[['peak_week_rps','peak_wis','peak_logwis','large_brier','reversal_brier','direction_rps','change_wis']].mean()
    return stats.assign(n=by.size(),n_rising=by.rising.sum()).reset_index(),updated


def curvature(years=EARLY,spacing=1):
    with np.load(PANEL) as p:
        dates = p['dates'].astype('datetime64[D]')
        assert p['locations'][-1]=='US'
        c = [list(p['target_names']).index(t) for t in P.targets]
        x = p['targets'][:,:-1,c].astype(float)
    days = np.array([saturday(y) for y in years])[:,None]+[0,7]
    j = np.searchsorted(dates,days)
    for k in (-spacing,0,spacing):
        np.testing.assert_array_equal(dates[j+k],days+7*k)
        assert np.isfinite(x[j+k]).all()
    log = np.log(x+[5.,.0005])
    residual = log[j]-(log[j-spacing]+log[j+spacing])/2
    return np.median(residual,axis=2).mean(0)


def adjustment(dates,season,years=EARLY,spacing=1,weight=(.5,1.),shift=0):
    assert all(f'{y}-{y+1}' in P.training_folds and f'{y}-{y+1}'!=season for y in years)
    change = curvature(years,spacing)
    christmas = saturday(int(season[:4]))
    ratio = np.ones((*dates.shape,2,1))
    for j,delta in enumerate(change):
        ratio[dates==christmas+7*(j+shift)] = np.exp(delta*weight)[:,None]
    return ratio


def transform(q,ratio):
    z = q*ratio
    z[...,0,:] = np.floor(z[...,0,:]+.5)
    z[...,1,:] = z[...,1,:].clip(0,.25)
    return z


def pilot():
    from shortlist import PILOT, candidates
    from trajectory import metrics, direction
    rows,windows = [],[]
    for season in P.folds:
        f,models = candidates('flu',season,'archived',PILOT['flu'])
        assert tuple(f['targets'])==P.targets and f['locations'][-1]=='US'
        folder = Path('data/experiments/rp16-flu-delays/rises')
        # Use the same seven issues for both one-week date shifts and the main test.
        week = (f['dates']-saturday(season[:4])).astype(int)//7
        i = np.flatnonzero(((week>=-1)&(week<=2)).any(1))
        assert len(i)==7 and f['mask'][i].all()
        other = tuple(int(s[:4]) for s in P.training_folds if s!=season)
        options = dict(unchanged=dict(weight=(0.,0.)),early={},other_three=dict(years=other),
                       earlier=dict(shift=-1),later=dict(shift=1),half=dict(weight=(.25,.5)),
                       double=dict(weight=(1.,2.)),two_weeks=dict(spacing=2,weight=(.25,.5)))
        for rate in ('base','slow'):
            with np.load(folder/f'{season}-archived-{rate}'/'examples.npz') as saved:
                for k in ('dates','locations','targets','mask','past','truth'):
                    np.testing.assert_array_equal(f[k],saved[k])
                samples = saved['ed_paths'][i]
            original = models['gap_blend' if rate=='base' else 'gap_blend_slow'][:,i]
            for model,kwargs in options.items():
                ratio = adjustment(f['dates'][i],season,**kwargs)
                q = transform(original,ratio)
                draws = transform(samples,ratio[:,None])
                if model=='unchanged':
                    np.testing.assert_array_equal(q,original)
                    np.testing.assert_array_equal(draws,samples)
                for c,target in enumerate(f['targets']):
                    count = c==0
                    y = f['truth'][i,:,c,:-1]
                    keys = dict(season=season,rate=rate,model=model,target=target)
                    r = scores(q[:,:,:,c,:-1].reshape(len(q),-1).T,y.ravel(),count)
                    day,h,l = np.indices(y.shape).reshape(3,-1)
                    rows.append(r.assign(**keys,ref=f['dates'][i[day],0],h=h,week=week[i[day],h],
                                         location=f['locations'][l],factor=ratio[day,h,c,0]))
                    x = draws[:,:,:,c,:-1].transpose(0,3,1,2).reshape(-1,128,4)
                    truth = y.transpose(0,2,1).reshape(-1,4)
                    past = f['past'][i,c,:-1].ravel()
                    rise = np.isfinite(past)
                    stats = metrics(x,truth,count)
                    for k,v in direction(x[rise],truth[rise],past[rise],count).items():
                        stats.loc[rise,k] = v.astype(float)
                    windows.append(stats.assign(**keys,rising=rise,ref=f['dates'][i,0].repeat(51)))
    keys = ['season','rate','model','target','ref']
    d = pd.concat(rows)
    by = d.groupby(keys+['h','week','factor'])
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'flu-christmas-weeks.csv')
    by = pd.concat(windows).groupby(keys)
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'flu-christmas-paths.csv')
    t = d.groupby(['season','target','model']).wis.mean().unstack()
    print((100*(t.div(t.unchanged,axis=0)-1)).round(2).to_string())


def plot():
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT/'flu-christmas-weeks.csv')
    d = d[d.week.isin([0,1]) & d.model.isin(['unchanged','early'])]
    assert d.n.eq(51).all() and d.groupby(['season','target','week','h','model']).size().eq(2).all()
    means = d.groupby(['season','target','week','model']).wis.mean().unstack()
    fig,axes = plt.subplots(1,2,figsize=(11.7,7.3))
    fig.subplots_adjust(left=.14,right=.964,top=.728,bottom=.366,wspace=.38)
    fig.text(.055,.916,'Flu forecasts   /   Most of the ED gain came in Christmas week',fontsize=17,weight='bold')
    fig.text(.055,.854,'Weighted interval score for 50 states and DC, averaged over four forecast leads and two learning rates. Lower is better.',fontsize=10.5)
    for c,ax in enumerate(axes):
        table = means.xs(P.targets[c],level='target')
        y = np.array([3.5,2.5,1.,0.])
        labels = [pd.Timestamp(saturday(s[:4])+7*j).strftime('%b %-d, %Y') for s,j in table.index]
        ax.hlines(y,table.unchanged,table.early,lw=3,color='#b4c7cf')
        for key,label,color,marker in [('unchanged','Original blend','#92512d','o'),('early','Holiday adjustment','#047466','D')]:
            ax.scatter(table[key],y,s=64,color=color,zorder=3,marker=marker,label=label)
        for i,pct in enumerate(100*(table.early/table.unchanged-1)):
            ax.text(1.01,y[i],f'{pct:+.1f}%',transform=ax.get_yaxis_transform(),va='center',
                    color='#047466' if pct<0 else '#92512d',fontsize=10,weight='bold')
        ax.set_yticks(y,labels,fontsize=9)
        ax.set_ylim(-.52,4.02)
        ax.set_xlim((70,208) if not c else (.6,2.6))
        ax.set_title(['Hospital admissions','ED visit share in percentage points'][c],pad=12,weight='bold',fontsize=12)
        ax.axhline(1.75,color='#e1e7eb')
        ax.grid(axis='x',color='#e1e7eb',lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.284),frameon=False,ncol=2,fontsize=10.5)
    fig.text(.055,.222,
        'Each model learned revised admissions and ED shares from simulated preliminary reports for the other three seasons of 2022–23 through\n'
        '2025–26. Archived Wednesday inputs kept gaps. Admissions use B7 and a holiday network when current, or trees and a network trained\n'
        'with gaps. ED uses half trees, a quarter B7 and a quarter holiday network trained with ED delays. The same models supplied both forecasts.\n'
        'The adjustment uses the two Christmas periods in 2022 and 2023. It multiplies admissions by 1.106 then 1.054 and ED by 1.238 then 0.980.\n'
        'The test covers two winters. Both informed the choice of adjustment. Four leads per week share the same outcome.',
        va='top',fontsize=9.55,linespacing=1.5)
    fig.savefig(OUT/'flu-christmas.png',dpi=165)


if __name__=='__main__':
    pilot()
    plot()

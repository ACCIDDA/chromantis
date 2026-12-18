"""A two-week holiday effect in RSV forecasts, including what follows the last observed spike.

Estimate admissions offsets from flu and COVID before mandatory RSV reporting.
Estimate ED offsets from RSV alone. Subtract only the effect at the latest
report available to that target and location. Treat both test winters as pilots.
"""
import numpy as np
import pandas as pd

from christmas import saturday
from fall import OUT, scores
from holiday_levels import levels
from refit import path_scores
from seasons import PROBLEM


def offsets(disease='rsv'):
    data = pd.read_csv(OUT/'holiday-transfer-training.csv')
    assert set(data.year)=={2022,2023}
    h = data.groupby(['kind','disease','week']).delta.mean().unstack()
    assert disease in ('rsv','covid')
    a = h.loc['nhsn'].loc[['flu','covid']].mean().values if disease=='rsv' else h.loc[('nhsn',disease)].values
    e = h.loc[('nssp',disease)].values
    return .5*levels(np.column_stack([a,e]))


def change(f,q,s,delta,subtract=True,shift=0):
    # Same members throughout the forecast. Change each weekly distribution
    # by the holiday effect remaining since the last visible report.
    week = (f['dates']-saturday(s[:4])).astype(int)//7-shift
    last = week[:,0,None,None]-1-f['age']
    factor = np.zeros(q.shape[1:])
    for j,d in enumerate(delta):
        factor[week==j] = d[:,None]
        if subtract:
            factor -= ((last==j)&(f['age']>=0))[:,None]*d[:,None]
    y = q*np.exp(factor)
    y[:,:,:,0] = np.floor(y[:,:,:,0]+.5)
    y[:,:,:,1] = y[:,:,:,1].clip(0,1)
    return y


def compare(f,q,draws,s,rate,folder,confirm):
    from blend_paths import match_quantiles
    delta = offsets(f['targets'][0].split('_')[1])
    week = (f['dates'][:,0]-saturday(s[:4])).astype(int)//7
    use = (week>=-4)&(week<=4)
    assert use.sum()==9 and f['mask'][use].all() and f['locations'][-1]=='US'
    window = {k:f[k][use] for k in ['dates','truth','mask','past','age']}
    window.update(locations=f['locations'],targets=f['targets'])
    variants = [('original',0,False,0),('relative',1,True,0),('absolute',1,False,0),('weak',.5,True,0)]
    if not confirm:
        variants.extend([('strong',2,True,0),('earlier',1,True,-1),('later',1,True,1)])
    weekly,paths = [],[]
    margins = {}
    for model,scale,subtract,shift in variants:
        y = change(f,q,s,delta*scale,subtract,shift)
        np.testing.assert_array_equal(y[:,~use],q[:,~use])
        if model=='original':
            np.testing.assert_array_equal(y,q)
        margins[model] = y[:,use]
        for c,target in enumerate(f['targets']):
            a = margins[model][:,:,:,c,:-1].reshape(len(q),-1).T
            truth = window['truth'][:,:,c,:-1].ravel()
            r = scores(a,truth,c==0)
            weekly.append(r.assign(model=model,season=s,rate=rate,target=target,ref=f['dates'][use,0].repeat(204),
                h=np.tile(np.arange(4).repeat(51),use.sum()),week=week[use].repeat(204)))
    ids = np.random.default_rng(968).choice(4096,128,replace=False)
    assert draws.shape==(len(week),4096 if confirm else 128,4,2,52)
    examples = []
    for i,j in enumerate(np.flatnonzero(use)):
        order = draws[j].argsort(axis=0,kind='stable')
        w = {k:v[i:i+1] if k not in ('targets','locations') else v for k,v in window.items()}
        for model,y in margins.items():
            z = match_quantiles(order,y[:,i])
            if confirm and model=='relative':
                examples.append(z[ids])
            r = path_scores(z[None],w,dict(model=model,season=s,rate=rate))
            paths.append(r[r.location!='US'])
    if confirm:
        np.savez_compressed(folder/'holiday.npz',samples=examples,member=ids,q=margins['relative'],**window)
    keys = ['target','season','model','rate','ref']
    result = {}
    for rows,title,by in [(paths,'paths',keys),(weekly,'weeks',keys+['week','h'])]:
        g = pd.concat(rows).groupby(by)
        assert g.size().eq(51).all()
        table = g.mean(numeric_only=True).assign(n=g.size()).reset_index()
        if confirm:
            table.to_csv(folder/f'holiday-{title}.csv',index=False)
        result[title] = table
    return result


def evaluate():
    from rsv_mix import inputs,mixtures,ROOT
    root = ROOT.with_name('rp16-rsv-context')
    results = []
    for s in PROBLEM.folds:
        f,tree = inputs(s,'archived')
        for rate in ['base','slow']:
            name = rate+'.code0.changes.half'
            with np.load(root/'paired'/name/f'rsv-{s}-archived.npz') as z, np.load(
                    root/'trajectories'/f'{name}-{s}-archived.npz') as draws:
                for k in ('targets','dates','locations'):
                    np.testing.assert_array_equal(f[k],z[k])
                    np.testing.assert_array_equal(f[k],draws[k])
                q = mixtures(f,z['q'],tree)['short_gap']
                results.append(compare(f,q,draws['samples'],s,rate,None,False))
    for key in ('paths','weeks'):
        pd.concat(r[key] for r in results).to_csv(OUT/f'rsv-holiday-{key}.csv',index=False)


def covid():
    """Apply the same rule to COVID, using its own 2022 and 2023 reports for both targets."""
    from covid_link import PILOT
    from shortlist import FRESH, candidates
    results = []
    for s in PROBLEM.folds:
        f,m = candidates('covid',s,'archived',FRESH['covid'])
        for rate in ('base','slow'):
            with np.load(PILOT/f'{s}-archived-{rate}'/'paired-members.npz') as data:
                for k in ('past','dates','targets','mask','locations','age'):
                    np.testing.assert_array_equal(f[k],data[k])
                np.testing.assert_array_equal(f['truth'][f['mask']],data['truth'][f['mask']])
                results.append(compare(f,m['scaled_quarter'],data['quarter_changes'],s,rate,None,False))
    for key in ('paths','weeks'):
        pd.concat(r[key] for r in results).to_csv(OUT/f'covid-holiday-{key}.csv',index=False)


def plot(disease='rsv'):
    import matplotlib.pyplot as plt
    from compact_paths import compact
    from fall import MED
    from rsv_mix import ROOT,inputs,mixtures
    root = ROOT.with_name('rp16-rsv-context')
    weeks = pd.read_csv(OUT/f'{disease}-holiday-weeks.csv')
    weeks = weeks[weeks.target==f'nhsn_{disease}_admissions']
    ink,teal,rust = '#1a3046','#007565','#ab4b1d'
    fig,axes = plt.subplots(2,2,figsize=(13.4,9.6))
    fig.subplots_adjust(left=.10,right=.955,top=.814,bottom=.237,wspace=.20,hspace=.46)
    fig.text(.046,.944,f'{disease.upper()} admissions   /   How long should a holiday spike carry forward?',
             weight='bold',color=ink,fontsize=18)
    fig.text(.046,.897,'50 states and DC    •    Four forecast weeks per Wednesday    •    Lower weighted interval score (WIS) is better',
             color=ink,fontsize=11)
    samples = []
    for j,s in enumerate(PROBLEM.folds):
        if disease=='covid':
            from covid_link import PILOT
            from shortlist import FRESH,candidates
            f,m = candidates(disease,s,'archived',FRESH[disease])
            q = m['scaled_quarter']
            path,key = PILOT/f'{s}-archived-base'/'paired-members.npz','quarter_changes'
        else:
            f,t = inputs(s,'archived')
            name = 'base.code0.changes.half'
            with np.load(root/'paired'/name/f'rsv-{s}-archived.npz') as z:
                q = mixtures(f,z['q'],t)['short_gap']
            path,key = root/'trajectories'/f'{name}-{s}-archived.npz','samples'
        ax,b = axes[:,j]
        for a in (ax,b):
            a.spines[:].set_visible(False)
            a.grid(axis='y',color='#e4e9ec',lw=.8)
            a.set_axisbelow(True)
            a.tick_params(length=0,pad=6,labelsize=9)
        d = weeks[weeks.season==s].groupby(['ref','model']).wis.mean().unstack()
        dates = pd.to_datetime(d.index)-pd.Timedelta(days=3)
        ax.plot(dates,d.original,'o--',ms=5,color=rust,lw=2,label='Original blend')
        ax.plot(dates,d.relative,'o-',ms=5,color=teal,lw=2,label='Holiday adjustment')
        ax.set_xticks(dates[::2],dates[::2].strftime('%b %d'))
        ax.set_title(f'{s}    /    Mean WIS by issue date',loc='left',pad=11,weight='bold',color=ink)
        if not j:
            ax.set_ylabel('Admissions WIS')
            ax.legend(frameon=False,loc='lower center',ncol=2,fontsize=9)
        ax.set_ylim(0,d[['original','relative']].max().max()*1.08)
        i, = np.where(f['dates'][:,0]==saturday(s[:4])+14)[0]
        l = list(f['locations']).index('CA')
        with np.load(path) as bank:
            revised = change(f,q,s,offsets(disease))
            draws = compact(bank[key][i:i+1],revised[:,i:i+1])[0]
            member,h,loc = np.indices((128,4,52)).reshape(3,-1)
            samples.append(pd.DataFrame(dict(issue=f['dates'][i,0]-3,member=bank['member'][member],
                location=f['locations'][loc],week_end=f['dates'][i,h],horizon=h,
                admissions=draws[member,h,0,loc].astype(int),ed_percent=100*draws[member,h,1,loc],
                observed_admissions=f['truth'][i,h,0,loc].astype(int),
                observed_ed_percent=f['truth'][i,h,1,loc]*100)))
        dates = pd.to_datetime(f['dates'][i])
        b.plot(dates,draws[:24,:,0,l].T,color=teal,lw=1,alpha=.18)
        b.plot(dates,q[MED,i,:,0,l],color=rust,ls='--',lw=2.2,label='Original median')
        b.plot(dates,revised[MED,i,:,0,l],color=teal,lw=2.2,label='Adjusted median')
        b.plot(dates,f['truth'][i,:,0,l],'o-',ms=5,lw=2,color=ink,label='Observed')
        b.set_xticks(dates,dates.strftime('%b %d'))
        b.set_title(f'California    /    Forecast issued {str(f["dates"][i,0]-3)}',loc='left',pad=10,weight='bold',color=ink)
        if not j:
            b.set_ylabel('Weekly admissions')
            fig.legend(*b.get_legend_handles_labels(),frameon=False,ncol=3,bbox_to_anchor=(.5,.184),
                       loc='upper center',fontsize=10)
    fig.text(.045,.115,'Archived Wednesdays. Each fit used the other three seasons of 2022–23 through 2025–26. The growth GRU learned revised admissions and ED shares',fontsize=9)
    if disease=='covid':
        fig.text(.045,.092,'from simulated early reports. We matched its paths to 75% six-model neural and 25% boosted tree quantiles, using only trees when admissions were late.',fontsize=9)
        fig.text(.045,.069,'We estimated Christmas and the next week’s offsets from 2022 and 2023 COVID reports, then removed the offset already in the last visible report.',fontsize=9)
    else:
        fig.text(.045,.092,'from simulated early reports with gaps. With current admissions, blend the GRU and four neural models equally, then give trees 25%. For a one-week',fontsize=9)
        fig.text(.045,.069,'delay, use equal GRU and trees. Adjust for Christmas and the next week relative to the last visible report using 2022 and 2023 flu and COVID patterns.',fontsize=9)
    fig.text(.045,.046,'Top panels average two learning rates. Thin lines show 24 adjusted four-week paths at the faster rate. Both winters informed this retrospective test.',fontsize=9)
    fig.savefig(OUT/f'{disease}-holiday.png',dpi=155)
    pd.concat(samples).sort_values(['issue','location','member','horizon']).to_csv(OUT/f'{disease}-holiday-samples.csv',index=False)


if __name__=='__main__':
    evaluate()
    plot()

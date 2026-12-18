"""Did a late flu season still have room to grow after the holidays?

Use only the ED shares for the last two pre-Christmas weeks that had
been reported by that Wednesday. Compare the latest sufficiently complete
week with the same states and relative week in 2023, the previous winter
with a December rise. A sensitivity check includes the early 2022 wave.
The two test winters motivated the hypothesis. They are not a prospective test.
"""
import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from christmas import P, PANEL, saturday, transform
from fall import OUT, scores
from flu_release import forecasts
from holiday_levels import candidates
from refit import path_scores
from shortlist import FRESH, ROOT
from synchrony import evaluate as counts


def signals(f,season):
    panel = for_hub(load(PANEL),'flusight')
    dates = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    np.testing.assert_array_equal(panel['locations'],f['locations'])
    assert f['locations'][-1]=='US' and int(season[:4])>2023
    c = list(panel['target_names']).index('nssp_flu_proportion')
    ref = f['dates'][:,0]
    week = (ref-saturday(season[:4])).astype(int)//7
    rows = []
    for i in np.flatnonzero((week>=0)&(week<=4)):
        j = np.searchsorted(issued,ref[i]-3)
        assert issued[j]==ref[i]-3
        for lag in (1,2):
            days = [saturday(y)-7*lag for y in (2022,2023,season[:4])]
            a,b,k = np.searchsorted(dates,days)
            np.testing.assert_array_equal(dates[[a,b,k]],days)
            assert dates[k]<issued[j]
            x = panel['asof_targets'][j,k,:-1,c]
            use = np.isfinite(x)
            if use.sum()<35:
                continue
            old = panel['targets'][[a,b],:-1,c][:,use]
            assert np.isfinite(old).all()
            now = np.median(x[use])
            r,s = np.median(old,axis=1)
            rows.append(dict(i=i,season=season,issue=issued[j],week=week[i],lag=lag,
                             source=dates[k],n=use.sum(),current=now,early=r,rising=s,
                             signal=np.log(s/now),both=np.log(np.sqrt(r*s)/now)))
    return pd.DataFrame(rows)


def adjust(q,f,season,d,*,strength=.5,key='signal',lag=None,smooth=False):
    # No effect on h0 or the two holiday levels.
    signal = np.zeros(len(f['dates']))
    selected = d if lag is None else d[d.lag==lag]
    for row in selected.sort_values('lag').drop_duplicates('i').itertuples():
        signal[row.i] = getattr(row,key)
    week = (f['dates']-saturday(season[:4])).astype(int)//7
    ramp = (np.arange(4)/3)*((week>=2)&(week<=5))
    if smooth:
        # Fade by issue so a path never jumps back to baseline at week six.
        ramp = (np.arange(4)/3)*(week>=2)*np.clip((5-week[:,:1])/3,0,1)
    factor = np.exp(strength*signal.clip(-np.log(2),np.log(2))[:,None]*ramp)
    return transform(q,factor[:,:,None,None])


def state_signal(f,season,d,reference=False):
    """Compare each state with the median ED share on the same pre-Christmas Saturday."""
    panel = for_hub(load(PANEL),'flusight')
    np.testing.assert_array_equal(panel['locations'],f['locations'])
    dates = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    c = list(panel['target_names']).index('nssp_flu_proportion')
    z = np.zeros((len(f['dates']),52))
    for row in d[d.lag==1].itertuples():
        source,issue = np.datetime64(row.source,'D'),np.datetime64(row.issue,'D')
        a,b = np.searchsorted(dates,[saturday(2023)-7,source])
        j = np.searchsorted(issued,issue)
        assert dates[a]==saturday(2023)-7 and dates[b]==source<issued[j]==issue
        assert issue==f['dates'][row.i,0]-3 and source==saturday(season[:4])-7
        now = panel['asof_targets'][j,b,:-1,c].astype(float)
        use = np.isfinite(now)
        assert use.sum()==row.n and row.n>=35
        np.testing.assert_allclose(np.median(now[use]),row.current)
        x = -np.log(now[use]+.0005)
        if reference:
            x += np.log(panel['targets'][a,:-1,c][use]+.0005)
        z[row.i,:-1][use] = x-np.median(x)
    assert np.isfinite(z).all()
    return z.clip(-np.log(2),np.log(2))


def regional(q,f,season,z,strength=.25):
    # Preserve h0, the two holiday levels, missing states and the separate US forecast.
    week = (f['dates']-saturday(season[:4])).astype(int)//7
    ramp = (np.arange(4)/3)*(week>=2)*np.clip((5-week[:,:1])/3,0,1)
    factor = np.exp(strength*ramp[:,:,None]*z[:,None,:])
    y = transform(q,factor[:,:,None,:])
    np.testing.assert_array_equal(y[..., -1],q[..., -1])
    return y


def evaluate():
    from compact_paths import compact
    w,p,j,audit,peer = [],[],[],[],[]
    for s in P.folds:
        for rate in ('base','slow'):
            f,m = forecasts(s,'archived',rate,FRESH['flu'])
            if rate=='base':
                d = signals(f,s)
                local = state_signal(f,s,d)
                relative = state_signal(f,s,d,reference=True)
                audit.append(d)
            q = candidates(f,m['current_ed'],s)['holiday_split']
            options = dict(unchanged=q,half=adjust(q,f,s,d),quarter=adjust(q,f,s,d,strength=.25),
                           full=adjust(q,f,s,d,strength=1.),both=adjust(q,f,s,d,key='both'),
                           same_week=adjust(q,f,s,d,lag=2),opposite=adjust(q,f,s,d,strength=-.5))
            options.update(smooth=adjust(q,f,s,d,smooth=True),
                           smooth_wait=adjust(q,f,s,d,smooth=True,lag=1),
                           smooth_full=adjust(q,f,s,d,smooth=True,lag=1,strength=1.))
            prior = options['smooth_wait']
            options.update(local=regional(prior,f,s,local),local_only=regional(q,f,s,local),
                           state_ratio=regional(prior,f,s,relative),
                           local_weak=regional(prior,f,s,local,.125),
                           local_strong=regional(prior,f,s,local,.5),
                           local_reverse=regional(prior,f,s,local,-.25))
            if rate=='base':
                import subprocess
                from flu_peers import COMMIT, HUB, compare
                assert subprocess.check_output(['git','-C',HUB,'rev-parse','HEAD'],text=True).strip()==COMMIT
                data,_ = compare(s,extras={k:options[k] for k in ('unchanged','smooth_wait','smooth_full')})
                use = data.ref.isin((saturday(s[:4])+7*np.arange(5)).astype(str))
                part = data[use & (data.location!='US')]
                by = part.groupby(['season','model','ref','h'])
                assert by.size().eq(51).all() and part.ref.nunique()==4
                peer.append(by[['wis','logwis','bias','c90']].mean().assign(n=by.size()).reset_index())
            week = (f['dates'][:,0]-saturday(s[:4])).astype(int)//7
            ix = np.flatnonzero((week>=0)&(week<=4))
            assert len(ix)==5 and f['mask'][ix].all()
            g = {k:f[k][ix] for k in ('dates','truth','mask','past')}
            g.update(locations=f['locations'],targets=f['targets'])
            folder = ROOT/FRESH['flu']/'rises'/f'{s}-archived-{rate}'
            with np.load(folder/'examples.npz') as z:
                for k in ('dates','locations','targets','truth','mask','past','age'):
                    np.testing.assert_array_equal(z[k],f[k])
                x = z['ed_paths'][ix]
            for model,margins in options.items():
                info = dict(season=s,rate=rate,model=model)
                np.testing.assert_array_equal(margins[:,:,0],q[:,:,0])
                np.testing.assert_array_equal(np.delete(margins,ix,axis=1),np.delete(q,ix,axis=1))
                sub = margins[:,ix]
                draws = compact(x,sub)
                stats = path_scores(draws,g,info)
                p.append(stats[stats.location!='US'])
                for i,day in enumerate(draws):
                    for row in counts(day,g,i,g['past'][i],model):
                        if row['link']=='joint':
                            j.append(dict(row,rate=rate,season=s))
                for c,t in enumerate(g['targets']):
                    y = g['truth'][:,:,c,:-1].ravel()
                    res = scores(sub[:,:,:,c,:-1].reshape(len(sub),-1).T,y,c==0)
                    w.append(res.assign(**info,target=t,ref=g['dates'][:,0].repeat(4*51),
                                        h=np.tile(np.arange(4).repeat(51),len(ix))))
    pd.concat(peer).to_csv(OUT/'flu-january-peers.csv',index=False)
    pd.concat(audit).to_csv(OUT/'flu-january-reports.csv',index=False)
    pd.DataFrame(j).to_csv(OUT/'flu-january-counts.csv',index=False)
    keys = ['target','season','model','rate','ref']
    by = pd.concat(w).groupby(keys+['h'])
    assert by.size().eq(51).all()
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'flu-january-weekly.csv')
    by = pd.concat(p).groupby(keys)
    assert by.size().eq(51).all()
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'flu-january-paths.csv')


def historical():
    # Historical outpatient ILI and hospital surveillance rates are different
    # series from the modern ED and admissions data. No scale transfer.
    years = np.arange(2010,2020)
    with np.load('data/processed/flu-sources-20261216.npz') as z:
        days = z['dates'].astype('datetime64[D]')
        assert days.max()<np.datetime64('2022-08-01')
        desired = np.array([saturday(y) for y in years])[:,None]+7*np.arange(-2,6)
        ix = np.searchsorted(days,desired)
        np.testing.assert_array_equal(days[ix],desired)
        states = ~np.isin(z['locations'],['pr','vi','nyc','ny_minus'])
        rate = z['flusurv'][ix]
        ili = z['values'][ix]
        sites = np.isfinite(rate).all(axis=(0,1)) & states
        keep = np.isfinite(ili[:,:2]).all(axis=(0,1)) & states
        assert sites.sum()>=10 and keep.sum()>=35
        home = ','.join(z['locations'][sites])
    r = rate[:,:,sites].mean(2)
    data = pd.DataFrame(dict(year=years,sites=home,states=keep.sum(),
        earlier=100*np.median(ili[:,0,keep],axis=1),before=100*np.median(ili[:,1,keep],axis=1),
        holiday=r[:,2:4].mean(1),later=r[:,4:].mean(1)))
    data['ratio'] = data.later/data.holiday
    data.to_csv(OUT/'flu-january-history.csv',index=False)
    print(data[['year','states','before','holiday','later','ratio']].round(3))
    print(data[['earlier','before','holiday','later','ratio']].corr(method='spearman').round(3))
    print([round(data.drop(i).before.corr(data.drop(i).ratio,method='spearman'),3) for i in data.index])


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    history = pd.read_csv(OUT/'flu-january-history.csv')
    weekly = pd.read_csv(OUT/'flu-january-weekly.csv')
    ink,teal,rust = '#20374d','#027565','#b05526'
    fig,(a,b) = plt.subplots(1,2,figsize=(13.4,8.4),gridspec_kw=dict(width_ratios=[.96,1.1]))
    fig.subplots_adjust(left=.081,right=.952,top=.765,bottom=.392,wspace=.32)
    fig.text(.044,.927,'Flu   /   How much growth is left after the holidays?',fontsize=18,color=ink,weight='bold')
    fig.text(.044,.871,'Older winters suggest a link between early activity and later growth. The forecast test uses a separate, more recent source.',fontsize=11,color=ink)
    a.set_title('2010–19   /   Hospital rate after the holidays',fontsize=11,loc='left',pad=14,weight='bold')
    a.axhline(1,color='#a0aaa9',ls='--',lw=1.1)
    a.scatter(history.before,history.ratio,color=ink,s=31,zorder=3)
    for row in history.itertuples():
        dy = {2011:-12,2016:9,2018:-12}.get(row.year,6)
        a.annotate(str(row.year),(row.before,row.ratio),xytext=(4,dy),textcoords='offset points',fontsize=8.5,color=ink)
    a.set(xlim=(.9,4.5),ylim=(.34,2.16),xticks=[1,2,3,4],yticks=[.5,1,1.5,2])
    a.set_yticklabels(['0.5×','1×','1.5×','2×'])
    a.xaxis.set_major_formatter(PercentFormatter(100,0))
    a.set_xlabel('Median outpatient ILI share just before Christmas',fontsize=10,labelpad=11)
    a.text(.97,1.93,'Above 1× means growth',ha='right',transform=a.get_yaxis_transform(),fontsize=9.5,color=ink)
    b.set_title('2024–26   /   Admission forecast error by lead',fontsize=11,loc='left',pad=14,weight='bold')
    d = weekly[weekly.target.str.startswith('nhsn')].pivot_table(index=['season','h'],columns='model',values='wis')
    for i,(season,color) in enumerate(zip(P.folds,[teal,rust])):
        g = d.loc[season]
        b.bar(np.arange(4)-.18+i*.36,100*(g.smooth_wait/g.unchanged-1),width=.33,label=season.replace('-','–'),color=color)
    b.axhline(0,color=ink,lw=.95)
    b.set_xticks(range(4),['Now','+1 week','+2 weeks','+3 weeks'])
    b.yaxis.set_major_formatter(PercentFormatter(100,0))
    b.set_xlabel('Change in WIS from using the ED signal. Lower is better.',fontsize=10,labelpad=11)
    b.legend(loc='lower left',frameon=False,fontsize=10)
    b.set_ylim(min(-24,b.get_ylim()[0]-1),1.5)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e3e7eb',lw=.8)
        ax.tick_params(length=0,pad=7,labelsize=9.5)
    fig.text(.044,.28,
        'Left    Each dot is a winter starting in the year shown. We compared mean FluSurv-NET rates in 12 reporting areas over the four weeks after the holiday pair\n'
        'with Christmas week and the following week. The horizontal axis uses revised outpatient influenza-like illness (ILI) reports from 49 jurisdictions.\n'
        'Right    Five archived Wednesdays per winter starting in Christmas week, with 255 state and DC forecasts at each lead. When the pre-Christmas ED share\n'
        'was available, we compared its median with the same states in 2023. Lower activity raised later weeks and higher activity lowered them. We used half the log\n'
        'ratio at three weeks, less at shorter leads, and faded the effect in January. Both forecasts use B7 and holiday networks with delay-trained networks and trees\n'
        'during gaps, plus the same holiday adjustments. Each fit used simulated preliminary reports and revised admissions and ED labels from the other three seasons\n'
        'of 2022–23 through 2025–26. Scores average two learning rates. Both test winters informed the rule. The historical comparison did not supply training labels.',
        fontsize=9.35,linespacing=1.42,va='top',color=ink)
    fig.savefig(OUT/'flu-january.png',dpi=165)


if __name__=='__main__':
    historical()
    evaluate()
    plot()

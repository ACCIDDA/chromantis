"""Explore the lower half of the flu admission distribution during a widespread rise.

The trigger and shrinkage grid were chosen after seeing the three seasons.
Keep external forecasts for scoring only. Never refit or alter member IDs.
"""
import subprocess
import numpy as np
import pandas as pd

from christmas import saturday
from compact_paths import compact
from fall import MED, OUT, scores
from fall_inputs import snapshots, SEASON
from seasons import PROBLEM
from flu_release import forecasts
from refit import path_scores, recent_rise
from shortlist import FRESH, ROOT
from widths import forecasts as fixed

METRICS = ['wis','logwis','c50','c90','below','above','bias','width90']


def rising(f,season,stop=True):
    assert f['locations'][-1]=='US' and len(f['locations'])==52
    majority = np.isfinite(f['past'][:,0,:-1]).sum(1)>=26
    eligible = majority[:,None] & (np.arange(4)>=2)
    if stop:
        eligible &= f['dates']<=saturday(season[:4])
    return eligible


def lift(q,active,fraction=.2):
    a = q.copy()
    low = q[:MED,:,:,0]
    a[:MED,:,:,0] = np.where(active[None,:,:,None],
        np.floor(low+fraction*(q[MED,:,:,0]-low)+.5),low)
    assert (np.diff(a,axis=0)>=0).all()
    return a


def peer_scores(s,m):
    from flu_peers import compare
    peer = 'NAU-ABERT' if s==SEASON else 'UMass-flusion'
    d,_ = compare(s,peers=[peer],extras=m)
    d = d[(d.location!='US') & d.model.isin([peer,'half_gaps','holidays','tree',*m])]
    if s==SEASON:
        assert len(d[d.model==peer])==1530
    total,omissions = [],[]
    for group in ('all','ref','end'):
        keep = d if group=='all' else d[d.groupby([group,'model','location']).h.transform('nunique')==4]
        if s==SEASON and group!='all':
            assert len(keep[keep.model==peer])==4*306
        by = keep.groupby(['model','h'])
        total.append(by[METRICS+['lower','median','upper']].mean().assign(
            n=by.size(),issues=by.ref.nunique(),season=s,balanced=group).reset_index())
        for h,z in keep.groupby('h'):
            for metric in ['wis','logwis']:
                t = z.groupby(['ref','model'])[metric].sum().unstack()
                assert t.notna().all().all()
                rest = t.sum()-t
                for model in ['half_gaps',*m]:
                    for ref in [peer,'half_gaps']:
                        if ref==model:
                            continue
                        delta = 100*(rest[model]/rest[ref]-1)
                        omissions.append(dict(season=s,balanced=group,h=h,metric=metric,model=model,
                            other=ref,change=100*(t[model].sum()/t[ref].sum()-1),best=delta.min(),
                            worst=delta.max(),wins=(t[model]<t[ref]).sum(),issues=len(t)))
    return pd.concat(total),pd.DataFrame(omissions)


def evaluate():
    from flu_peers import HUB, COMMIT
    assert subprocess.check_output(['git','-C',HUB,'rev-parse','HEAD'],text=True).strip()==COMMIT
    rows,paths,peers,checks = [],[],[],[]
    for s in [*PROBLEM.folds,SEASON]:
        f,m = fixed('flu',s)
        fall = s==SEASON
        for rate in (['fixed'] if fall else ['base','slow']):
            models = dict(half_gaps=m['half_gaps'])
            if fall:
                f['past'] = recent_rise(snapshots('flu','archived'),f['age'])
                folder = ROOT/'rp16-blend'/f'{s}-archived-holidays'
            else:
                g,p = forecasts(s,'archived',rate,FRESH['flu'])
                for k in ('dates','age','mask','truth','locations','targets'):
                    np.testing.assert_array_equal(f[k],g[k])
                f['past'] = g['past']
                models.update({k:p[k] for k in ('current_ed','split_wide')})
                folder = ROOT/FRESH['flu']/'rises'/f'{s}-archived-{rate}'
            with np.load(folder/'examples.npz') as z:
                for k in ('dates','age','mask','truth','locations','targets'):
                    np.testing.assert_array_equal(f[k],z[k])
                members = z['member']
                x = z['half_gaps' if fall else 'ed_paths']
            active = rising(f,s)
            later = rising(f,s,False) & ~active
            if rate!='slow':
                extras = {'lift20':lift(models['half_gaps'],active)}
                if not fall:
                    extras.update(current_ed=models['current_ed'],current_lift20=lift(models['current_ed'],active))
                peer,test = peer_scores(s,extras)
                peers.append(peer)
                checks.append(test)
            for name,q in models.items():
                if rate=='slow' and name=='half_gaps':
                    continue
                for fraction in (0,.1,.2,.4):
                    info = dict(season=s,rate=rate,model=name,fraction=fraction)
                    a = lift(q,active,fraction)
                    for group,mask in [('season',np.ones_like(active)),('through_christmas',active),('after',later)]:
                        if not mask.any():
                            continue
                        v = lift(q,later,fraction) if group=='after' else a
                        i,h,l = np.nonzero(f['mask'][:,:,0,:-1]&mask[:,:,None])
                        if not len(i):
                            continue
                        d = scores(v[:,i,h,0,l].T,f['truth'][i,h,0,l],True)
                        rows.append(dict(**info,group=group,n=len(d),issues=len(set(i)),**d.mean()))
                    if fraction not in (0,.2) or name=='half_gaps' and not fall:
                        continue
                    draws = compact(x,a)
                    result = path_scores(draws,f,info)
                    paths.append(result[(result.target==f['targets'][0]) & (result.location!='US') &
                                        result.ref.isin(f['dates'][active.any(1),0])])
                    if fall and fraction==.2:
                        np.savez_compressed(OUT/'flu-lift20.npz',draws=draws,quantiles=a,member=members,
                            **{k:f[k] for k in ['dates','locations','targets','mask','truth']})
    pd.DataFrame(rows).to_csv(OUT/'flu-floor.csv',index=False)
    by = pd.concat(paths).groupby(['season','rate','model','fraction'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'flu-floor-paths.csv')
    pd.concat(checks).to_csv(OUT/'flu-floor-omissions.csv',index=False)
    d = pd.concat(peers)
    d.to_csv(OUT/'flu-floor-peers.csv',index=False)
    print(d.query("balanced=='end' and season==@SEASON and h==3").round(5).to_string(index=False))


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    d = pd.read_csv(OUT/'flu-floor-peers.csv').query("season==@SEASON and balanced=='end'")
    with np.load(OUT/'flu-lift20.npz') as z:
        # Last fully observed issue, most populous state.
        i = np.where(z['mask'][:,:,0,:-1].all((1,2)))[0][-1]
        l = list(z['locations']).index('CA')
        member,h,loc = np.indices((128,4,52)).reshape(3,-1)
        pd.DataFrame(dict(issue=z['dates'][i,0]-3,location=z['locations'][loc],
            member=z['member'][member],week_end=z['dates'][i,h],horizon=h,
            admissions=z['draws'][i,member,h,0,loc].astype(int),
            observed=z['truth'][i,h,0,loc].astype(int))).sort_values(
                ['location','member','horizon']).to_csv(OUT/'flu-paths-2026-11-18.csv',index=False)
        x = z['draws'][i,:,:,0,l]
        y = z['truth'][i,:,0,l]
        dates = pd.to_datetime(z['dates'][i])
        assert str(dates[0].date())=='2026-11-21'
    fig,(ax,b) = plt.subplots(1,2,figsize=(13.6,7.4))
    fig.subplots_adjust(left=.096,right=.965,top=.76,bottom=.346,wspace=.28)
    ink,teal,rust = '#223449','#00786b','#b24c1b'
    fig.text(.048,.925,'Flu admissions   /   How much room should we leave for a decline?',color=ink,weight='bold',fontsize=18)
    fig.text(.048,.866,'Fall 2026    •    50 states and DC    •    Same six outcome weeks ending November 7 to December 12 at each lead',fontsize=11)
    for a in (ax,b):
        a.spines[:].set_visible(False)
        a.grid(axis='y',color='#dfe5e6',lw=.7)
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=7,labelsize=9)
    ax.set_title('Mean log WIS    /    Lower is better',loc='left',fontsize=12,weight='bold',pad=15)
    for model,label,color,mark in [('half_gaps','Original replay',ink,'o'),('NAU-ABERT','NAU-ABERT filings',rust,'s'),
                                   ('lift20','Raised lower quantiles',teal,'^')]:
        g = d[d.model==model].sort_values('h')
        ax.plot(g.h,g.logwis,color=color,lw=2,marker=mark,label=label,ms=6,
                linestyle='--' if model=='lift20' else '-')
    ax.set_xticks(range(4),['Current','+1 week','+2 weeks','+3 weeks'])
    ax.set(xlim=(-.1,3.13),ylim=(.13,.201))
    ax.legend(loc='upper left',fontsize=9,frameon=False)
    b.set_title('California    /    Issued November 18',loc='left',fontsize=12,weight='bold',pad=15)
    b.plot(range(4),x[:24].T,color=teal,lw=1.2,alpha=.33)
    b.plot([],[],color=teal,label='24 adjusted paths')
    b.plot(range(4),y,color=ink,lw=2.7,marker='o',label='Observed admissions')
    b.set_xticks(range(4),dates.strftime('%b %d'))
    b.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    b.set_ylim(bottom=0,top=x[:24].max()*1.21)
    b.legend(loc='upper left',frameon=False,fontsize=9,ncol=2)
    fig.text(.048,.239,
        'We averaged B7 and exact-date holiday network quantiles, using pooled change trees when the latest admission or ED report was missing. Training used simulated\n'
        'preliminary reports and revised admission and ED labels from 2022–23 through 2025–26. Wednesday replays from October 14 to December 9 left gaps unfilled.\n'
        'When at least 26 of 51 locations were rising, we moved the lower 11 quantiles 20% toward the median at weeks two and three through Christmas week. We kept\n'
        'the same 128 holiday network members together across weeks, adjusting their values to reproduce the weekly quantiles. The California median missed the turn.\n'
        'The rule was chosen after reviewing these seasons. Removing one issue at a time changes which model wins at week three. NAU-ABERT training dates are unknown.',
        va='top',fontsize=9.35,linespacing=1.55,color=ink)
    fig.savefig(OUT/'flu-floor.png',dpi=170)


if __name__=='__main__':
    evaluate()
    plot()

"""Compare saved flu admission forecasts with filed teams, never using their values as predictors."""
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from blend_paths import margins
from coupling import tree_quantiles
from fall import OUT, LEVELS, scores
from fall_inputs import SEASON
from fall_tasks import benchmark
from fall_trees import tree_quantiles as fall_trees
from hub_weeks import ARCHIVES
from matched import GEO
from seasons import PROBLEM
from strict import reference

REPO,ENSEMBLE,COMMIT = ARCHIVES['flu']
HUB = Path('production/hubs')/REPO
OLDER = ['UMass-flusion',ENSEMBLE]
FALL = [*OLDER,'NAU-ABERT','LUcompUncertLab-puca','NU-EMBERS']
KEYS = ['ref','end','h','location']


def load_filed(team,dates):
    folder = HUB/'model-output'/team
    frames = []
    for ref in dates.astype(str):
        path = folder/f'{ref}-{team}.csv'
        if not path.exists():
            continue
        d = pd.read_csv(path,dtype={'location':str})
        assert d.reference_date.eq(ref).all()
        d = d[(d.output_type=='quantile') & (d.target=='wk inc flu hosp')].copy()
        d = d[d.horizon.between(0,3, inclusive='both')]
        d.output_type_id = d.output_type_id.astype(float)
        d = d.rename(columns=dict(reference_date='ref',target_end_date='end',horizon='h'))
        assert ((pd.to_datetime(d.end)-pd.to_datetime(d.ref)).dt.days==7*d.h).all()
        frames.append(d.pivot(index=KEYS,columns='output_type_id',values='value').reindex(columns=LEVELS))
    z = pd.concat(frames).dropna()
    assert z.index.is_unique and (z.to_numpy()>=0).all() and (np.diff(z.to_numpy(),axis=1)>=-1e-7).all()
    return z


def compare(s,*,extras=None,peers=None):
    fall = s==SEASON
    with np.load(benchmark('flu','archived') if fall else reference('flu',s)) as f:
        fixed = dict(f)
    tree = fall_trees(fixed) if fall else tree_quantiles(s,'archived')
    models = margins(fixed,tree)
    models.update({k:fixed[k] for k in ['b7','holidays','flusight']+(['submitted'] if fall else [])})
    if extras:
        assert not set(extras).intersection(models)
        models.update(extras)
    dates,locs = fixed['dates'],fixed['locations']
    i,h,l = np.nonzero(fixed['mask'][:,:,0])
    tasks = pd.DataFrame(dict(ref=dates[i,0].astype(str),end=dates[i,h].astype(str),h=h,
                              location=GEO.loc[list(locs)].to_numpy()[l],season=s,
                              gap=(fixed['age'][i,:,l]!=0).any(1),y=fixed['truth'][i,h,0,l]))
    index = pd.MultiIndex.from_frame(tasks[KEYS])
    assert index.is_unique
    q = {k:v[:,i,h,0,l].T for k,v in models.items()}
    support = []
    for team in (peers if peers is not None else FALL if fall else OLDER):
        z = load_filed(team,dates[:,0])
        q[team] = z.reindex(index).to_numpy()
        keep = index.isin(z.index) & (locs[l]!='US')
        support.append(dict(season=s,model=team,tasks=keep.sum(),refs=len(np.unique(i[keep]))))
    common = np.logical_and.reduce([np.isfinite(v).all(1) for v in q.values()])
    assert common.any()
    if fall and peers is None:
        np.testing.assert_array_equal(sorted(tasks.loc[~common,"location"]),["16","49"])
        assert (common & (locs[l]!='US')).sum()==1528
    tasks = tasks[common].reset_index(drop=True)
    y = tasks.y.to_numpy()
    records = []
    for name,values in q.items():
        v = values[common]
        stats = scores(v,y,True)
        # Split log WIS by forecast quantile, retaining the same 23-quantile denominator.
        delta = np.log1p(y)[:,None]-np.log1p(v)
        loss = 2*(LEVELS-(delta<0))*delta/len(LEVELS)
        for part,mask in [('lower',LEVELS<.5),('median',LEVELS==.5),('upper',LEVELS>.5)]:
            stats[part] = loss[:,mask].sum(1)
        np.testing.assert_allclose(stats.logwis,stats[['lower','median','upper']].sum(axis=1))
        records.append(pd.concat([tasks,stats],axis=1).assign(model=name))
    data = pd.concat(records,ignore_index=True)
    assert data.groupby(KEYS).size().eq(len(q)).all()
    return data,pd.DataFrame(support)


def plot(checks):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    d = checks.query("model=='half_gaps' and omit=='ref' and metric=='logwis'")
    fig,axes = plt.subplots(1,3,figsize=(13,7.5),sharey=True)
    fig.subplots_adjust(left=.101,right=.965,bottom=.349,top=.757,wspace=.13)
    fig.text(.045,.93,'Flu admissions  /  The lead changes with the forecast horizon',weight='bold',fontsize=18)
    fig.text(.045,.871,'Change in state and DC log WIS versus filed forecasts. Left of zero favors the Chromantis research replay.',fontsize=11)
    teams = [('UMass-flusion','#067369'),('NAU-ABERT','#a04311')]
    for j,(name,color) in enumerate(teams):
        fig.text(.047+.146*j,.81,name,color=color,weight='bold',fontsize=10.5)
    fig.text(.337,.81,'Lines span the results after removing one issue date at a time. They are not confidence intervals.',fontsize=9.5)
    labels = ['2024–25  ·  5,300 tasks','2025–26  ·  5,508 tasks','Fall 2026  ·  1,528 tasks']
    for col,(s,ax) in enumerate(zip([*PROBLEM.folds,SEASON],axes)):
        ax.axvline(0,color='#414c59',lw=1.1)
        for j,(team,color) in enumerate(teams[:2 if col==2 else 1]):
            sub = d[(d.season==s)&(d.peer==team)].set_index('h')
            for i,k in enumerate(['all','0','1','2','3']):
                z = sub.loc[k]
                y = 4-i+(.15-.30*j if col==2 else 0.)
                ax.plot([z.best,z.worst],[y,y],color=color,lw=1.6)
                ax.scatter(z.change,y,s=32,color=color,zorder=3)
                ax.text(z.worst+1.3,y,f'{z.change:+.1f}%',va='center',fontsize=9.1,color=color)
        for y in [.5,1.5,2.5,3.5]:
            ax.axhline(y,color='#dde2e5',lw=.75)
        ax.set(xlim=(-33,23),ylim=(-.44,4.44))
        ax.set_xticks([-30,-20,-10,0,10,20])
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.set_yticks([4,3,2,1,0],['All weeks','Current','+1 week','+2 weeks','+3 weeks'])
        ax.set_title(labels[col],fontsize=11.5,weight='bold',pad=10)
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.spines[:].set_visible(False)
    fig.text(.045,.246,
        'The replay averages B7 and exact-date holiday network quantiles. It uses pooled change trees for all four weeks when the latest admission or ED report is missing.\n'
        'This switch applied to 5,300 of 5,300 tasks in 2024–25, 116 of 5,508 in 2025–26 and 54 of 1,528 this fall. Whole holiday-network draws carry the weekly quantiles.\n'
        'Training used simulated preliminary reports and revised flu admissions and ED labels from the other three seasons of 2022–23 through 2025–26. The earlier replay\n'
        'uses a later training season. Fall used all four seasons and nine Wednesday archives from October 14 to December 9, with outcomes through December 12.\n'
        'All replays leave archive gaps unavailable. External training windows are unknown. NAU-ABERT filed only this fall in this archive. The fall comparison excludes\n'
        'two current-week forecasts absent from Flusion. The comparison is retrospective and the replay models were selected with knowledge of these seasons.',
        va='top',fontsize=9.2,linespacing=1.48)
    fig.savefig(OUT/'flu-peers.png',dpi=170)


def main():
    assert subprocess.check_output(['git','-C',HUB,'rev-parse','HEAD'],text=True).strip()==COMMIT
    records,coverage = zip(*(compare(s) for s in [*PROBLEM.folds,SEASON]))
    pd.concat(coverage).to_csv(OUT/'flu-peers-coverage.csv',index=False)
    data = pd.concat(records,ignore_index=True)
    metrics = ['wis','logwis','lower','median','upper','bias','mae','c50','c90','width90','below','above']
    totals,checks = [],[]
    for s,part in data.groupby('season'):
        us = part.location=='US'
        for group,mask in [('states',~us),('US',us),('fresh',~us&~part.gap),('gap',~us&part.gap)]:
            if not mask.any():
                continue
            for lead in ['all',0,1,2,3]:
                z = part[mask & ((part.h==lead) if lead!='all' else True)]
                if z.empty:
                    continue
                by = z.groupby('model')
                totals.append(by[metrics].mean().assign(season=s,group=group,h=lead,n=by.size(),
                                                       issues=by.ref.nunique()).reset_index())
                if group!='states':
                    continue
                # Drop a complete issue or target date at a time across every model and state.
                for unit in ('ref','end'):
                    for metric in ('wis','logwis'):
                        table = z.groupby([unit,'model'])[metric].sum().unstack()
                        if len(table)<=1:
                            continue
                        assert table.notna().all().all()
                        for peer in FALL if s==SEASON else OLDER:
                            for name in ('half_gaps','half','holidays','tree'):
                                rest = table.sum()-table
                                change = 100*(rest[name]/rest[peer]-1)
                                checks.append(dict(season=s,h=lead,metric=metric,model=name,peer=peer,
                                    omit=unit,change=100*(table[name].sum()/table[peer].sum()-1),
                                    best=change.min(),worst=change.max(),last=change.iloc[-1],
                                    wins=(table[name]<table[peer]).sum(),dates=len(table)))
    summary = pd.concat(totals,ignore_index=True)
    summary.to_csv(OUT/'flu-peers.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'flu-peers-omissions.csv',index=False)
    plot(pd.DataFrame(checks).astype({'h':str}))
    print(summary.query("group=='states' and h=='all'")[['season','model','issues','n','wis','logwis','c90']].round(4).to_string(index=False))


if __name__=='__main__':
    main()

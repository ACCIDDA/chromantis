"""Exploratory sensitivity to the scaled COVID tree weight. No new fitting.

One weight per issue, shared across horizons and locations. Compare against
reselecting using the most recent eight outcome weeks as known on that issue.
Both rules use the outage-trained trees if admissions are not current.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from chromantis.problem import Problem
from fall import OUT, loss, scores
from fall_inputs import SEASON, snapshots
from fall_tasks import benchmark
from issue_uncertainty import compare
from seasons import POP
from strict import reference

ROOT = Path('data/experiments/rp16-covid-scale-confirm')
WEIGHTS = np.arange(5)/4


def choices(prior,fixed,season,view):
    """Use the previously scored ED forecast unchanged and keep admission counts integer."""
    with np.load(ROOT/season/f'{view}-weekly.npz') as z:
        np.testing.assert_array_equal(z['previous'],prior)
        parent = prior[:,:,:,0]
        tree = z['regular-adjusted-smaller'][:,:,:,0]
        fallback = z['gaps-adjusted-smaller'][:,:,:,0]
        masks = fixed['age'][:,0]==0
        assert (masks==masks[:,:1]).all()
        counts = np.stack([np.floor((1-w)*parent+w*tree+.5) for w in WEIGHTS])
        np.testing.assert_array_equal(counts[2],z['regular-adjusted-smaller+parent'][:,:,:,0])
        assert (np.diff(counts,axis=1)>=0).all()
    return counts,masks[:,0],fallback


def forecasts(prior,fixed,season,view):
    counts,current,fallback = choices(prior,fixed,season,view)
    for j,key in enumerate(['neural','quarter','equal','three_quarters','trees']):
        q = prior.copy()
        q[:,:,:,0] = np.where(current[:,None,None],counts[j],fallback)
        yield key,q


def histories(panel,fixed,season,view):
    dates,loc = fixed['dates'],fixed['locations']
    if season==SEASON:
        eps = snapshots('covid',view)
        np.testing.assert_array_equal(loc,eps[0]['locations'])
        np.testing.assert_array_equal(dates,np.array([e['target_dates'] for e in eps],dtype='datetime64[D]'))
        return np.stack([np.where(e['available'][:,0],e['values'][:,0],np.nan) for e in eps])
    np.testing.assert_array_equal(panel['locations'],loc)
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    ref = dates[:,0]
    j = np.searchsorted(issued,ref-3)
    times = ref[:,None]-7*np.arange(12,0,-1)
    t = np.searchsorted(days,times)
    np.testing.assert_array_equal(issued[j],ref-3)
    np.testing.assert_array_equal(days[t],times)
    c = list(panel['target_names']).index('nhsn_covid_admissions')
    return panel['asof_targets'][j[:,None],t,:,c]


def update(counts,history,current,lag):
    """Past forecasts must have current inputs and enough visible state outcomes."""
    rows = []
    for i in range(len(current)):
        prev = []
        for gap in range(lag+1,min(i,8+lag)+1):
            take = np.isfinite(history[i,-gap,:-1])
            if take.sum()<26:
                continue
            y = history[i,-gap,:-1][take]
            costs = []
            for h in range(min(4,i-gap+1)):
                j = i-gap-h
                if not current[j]:
                    continue
                cost = np.array([loss(q[:,j,h,:-1].T[take],y).mean() for q in counts])
                costs.append(cost/max(1e-10,cost.mean()))
            if costs:
                prev.append(np.mean(costs,axis=0))
        rows.append(np.sum(prev,axis=0) if prev else np.zeros(len(WEIGHTS)))
    return np.stack(rows)


def main():
    p = Problem.load('problems/us-covid-short-term-coverage.json')
    panel = for_hub(load(p.panel),'covid')
    stats,tests,weeks = [],[],[]
    for s in [*p.folds,SEASON]:
        for v in (['archived','thursday'] if s==SEASON else ['archived']):
            with np.load(benchmark('covid',v) if s==SEASON else reference('covid',s)) as data:
                f = dict(data)
            with np.load(ROOT/s/f'{v}-weekly.npz') as z:
                prior = z['previous']
            np.testing.assert_array_equal(f['covid'][:,:,:,0],prior[:,:,:,0])
            dates = f['dates']
            np.testing.assert_array_equal(dates,dates[:,:1]+7*np.arange(4))
            assert (np.diff(dates[:,0])==7).all() and f['locations'][-1]=='US'
            x = histories(panel,f,s,v)
            np.testing.assert_array_equal(np.isfinite(x[:,-1]),f['age'][:,0]==0)
            counts,current,_ = choices(prior,f,s,v)
            grid = dict(forecasts(prior,f,s,v))
            weights = {k:np.full(len(dates),w) for k,w in zip(grid,WEIGHTS,strict=True)}
            for lag in [0,1,2]:
                risk = update(counts,x,current,lag)
                for center in (.25,.5):
                    for k in (.5,2.,8.):
                        choice = np.argmin(risk+k*(WEIGHTS-center)**2,axis=1)
                        weights[f'wait{lag}_prior{center}_penalty{k}'] = WEIGHTS[choice]
            i,h,l = np.nonzero(f['mask'][:,:,0]&current[:,None,None]&(f['locations']!='US'))
            y = f['truth'][i,h,0,l]
            large = POP.loc[f['locations'][l]].to_numpy()>=10_000_000
            groups = dict(states=i>=0,large=large,small=~large)
            for lead in range(4):
                groups[f'h{lead}'] = h==lead
                groups[f'large_h{lead}'] = (h==lead)&large
                groups[f'small_h{lead}'] = (h==lead)&~large
            rows = []
            for name,w in weights.items():
                pred = counts[(4*w[i]).astype(int),:,i,h,l]
                if name in grid:
                    np.testing.assert_array_equal(pred,grid[name][:,:,:,0][:,i,h,l].T)
                result = scores(pred,y,True).assign(tree_weight=w[i])
                for group,take in groups.items():
                    stats.append(dict(model=name,season=s,inputs=v,group=group,n=take.sum(),**result[take].mean()))
                by = result.assign(ref=dates[i,0]).groupby('ref')
                rows.append(by.mean().assign(n=by.size(),model=name).reset_index())
            d = pd.concat(rows)
            weeks.append(d.assign(season=s,inputs=v))
            calendar = pd.date_range(d.ref.min(),d.ref.max(),freq='7D')
            ix = pd.MultiIndex.from_product([calendar,weights],names=['ref','model'])
            full = d.set_index(['ref','model']).reindex(ix,fill_value=0).reset_index()
            pairs = [(k,b) for k in weights for b in ('neural','quarter','equal') if k!=b]
            for metric in ('wis','logwis'):
                for row in compare(full,pairs,metric,season=s,inputs=v):
                    tests.append(dict(row,issues=d.ref.nunique()))
    pd.DataFrame(stats).to_csv(OUT/'covid-weight.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/'covid-weight-uncertainty.csv',index=False)
    pd.concat(weeks).to_csv(OUT/'covid-weight-issues.csv',index=False)
    plot(pd.DataFrame(stats))


def plot(stats):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data = stats[(stats.season!=SEASON)|(stats.inputs=='thursday')]
    names = ['neural','quarter','equal','three_quarters','trees']
    labels = ['2024–25','2025–26','Fall 2026']
    fig,axes = plt.subplots(1,2,figsize=(12,7.2))
    fig.subplots_adjust(left=.09,right=.96,top=.76,bottom=.32,wspace=.24)
    fig.text(.05,.927,'COVID admissions   /   How much weight should the trees get?',fontsize=18,weight='bold')
    fig.text(.05,.871,'Change in state and DC WIS relative to the six neural models. Below zero is better.',fontsize=11)
    ax = axes[0]
    table = data[data.group=='states'].pivot(index='model',columns='season',values='wis').loc[names]
    for label,col,color in zip(labels,table.columns,['#007c78','#4666a5','#b0491b'],strict=True):
        y = 100*(table[col]/table[col].iloc[0]-1)
        ax.plot(100*WEIGHTS,y,marker='o',lw=2.1,ms=6,color=color,label=label)
    ax.set_xticks(WEIGHTS*100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel('Tree weight at every horizon',labelpad=8)
    ax.set_title('When the latest admission report was available',fontsize=11,weight='bold',pad=12)
    ax.legend(frameon=False,fontsize=9.5)
    ax = axes[1]
    w = data[data.season==SEASON].pivot(index='group',columns='model',values='wis')
    for label,key,color in [('Under 10 million','small','#b0491b'),('10 million or more','large','#4666a5')]:
        t = w.loc[[f'{key}_h{h}' for h in range(4)]]
        ax.plot(range(4),100*(t.equal/t.neural-1),marker='o',lw=2.1,color=color,label=label)
    ax.set_xticks(range(4),['Current','1 week','2 weeks','3 weeks'])
    ax.set_xlabel('Forecast horizon',labelpad=8)
    ax.set_title('Fall 2026 with 50% tree weight, by population',fontsize=11,weight='bold',pad=12)
    ax.legend(frameon=False,fontsize=9.5,loc='lower left')
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(100,0))
        ax.axhline(0,color='#65707b',lw=.8)
        ax.grid(axis='y',color='#e1e6ec')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    fig.text(.05,.209,
        'Fit on the other three seasons of 2022–26 for each held-out season, then all four for fall 2026. Five neural models used simulated preliminary\n'
        'histories and one used revised histories. The pooled quantile trees learned from simulated preliminary reports adjusted for recent revisions.\n'
        'All used revised admissions and ED labels. Trees also trained on half- and quarter-size admission histories and labels with ED unchanged.\n'
        'The replays used archived Wednesday inputs, with November 12 replacing the November 11 holiday. There were 6,834, 8,874 and 918 forecasts,\n'
        'respectively. The six fall issues from November 4 through December 9 influenced model selection. Only three have all four horizons observed.',
        fontsize=9.4,linespacing=1.45,va='top')
    fig.savefig(OUT/'covid-tree-weight.png',dpi=160)


if __name__=='__main__':
    main()

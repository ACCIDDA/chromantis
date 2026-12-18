"""How much does distinguishing locations add to the forecast of a turn?

Aggregate the saved probabilities from the full 4,096 trajectories. Pool
only among places already rising in that outcome, as known on Wednesday.
Compare with date-specific and date-and-region-specific mean probabilities.
No new fits or simulated paths. Include only dates when every rising
jurisdiction has a complete four-week outcome for that particular target.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from chromantis.dataset.extract import HHS_REGIONS
from export_paths import MODELS,ROOT
from fall import OUT
from issue_uncertainty import compare

REGION = {state:r for r,states in HHS_REGIONS.items() for state in states.split()}
FOLDS = ['2024-2025','2025-2026']
NAMES = {'flu':'Flu','rsv':'RSV','covid':'COVID'}
P = ['decline_prob','continue_prob']


def probabilities(d,s):
    root = ROOT/f'{d}-{s}-archived-base'
    a = pd.read_csv(root/'scores.csv.gz',parse_dates=['ref'])
    a = a[a.rising & a.model.isin(MODELS) & (a.location!='US')].copy()
    a['region'] = a.location.map(REGION)
    assert a.region.notna().all() and a[P].sum(axis=1).le(1).all()
    with np.load(root/'examples.npz') as f:
        assert set(f['locations'][:-1])==set(REGION)
        assert f['locations'][-1]=='US' and len(f['seeds'])==8
        for c,t in enumerate(f['targets']):
            rising = np.isfinite(f['past'][:,c,:-1])
            known = f['mask'][:,:,c,:-1].all(1)
            keep = (~rising|known).all(1)
            i,l = np.nonzero(rising & keep[:,None])
            grid = pd.MultiIndex.from_arrays([pd.to_datetime(f['dates'][i,0]),f['locations'][l]])
            b = a[(a.target==t)&a.ref.isin(grid.levels[0])]
            assert b.model.nunique()==len(MODELS)
            for model,g in b.groupby('model'):
                assert not g.duplicated(['ref','location']).any()
                assert grid.sort_values().equals(g.set_index(['ref','location']).index.sort_values())
                yield t,MODELS[model],g


def compute(d,s):
    for t,m,g in probabilities(d,s):
        actual = g[['decline_actual','continue_actual']].to_numpy(float)
        ps = dict(local=g[P],region=g.groupby(['ref','region'])[P].transform('mean'),
                  pooled=g.groupby('ref')[P].transform('mean'))
        for label,p in ps.items():
            # Each set of probabilities gives the same expected number of
            # reversals and continuations on this date across all rising states.
            np.testing.assert_allclose(p.groupby(g.ref).sum(),g.groupby('ref')[P].sum(),atol=1e-12)
            down,up = ((p.to_numpy()-actual)**2).T
            if label=='local':
                np.testing.assert_allclose(down+up,g.direction_rps,atol=1e-10)
            scores = pd.DataFrame(dict(ref=g.ref,decline=down,continued=up,direction=down+up))
            by = scores.groupby('ref')
            yield by.mean().assign(n=by.size(),model=label,forecast=m,season=s,target=t).reset_index()


def summarize():
    data = pd.concat(z for d in NAMES for s in FOLDS for z in compute(d,s))
    keys = ['season','target','forecast']
    results = []
    for key,g in data.groupby(keys):
        ix = pd.MultiIndex.from_product([pd.date_range(g.ref.min(),g.ref.max(),freq='7D'),g.model.unique()],
                                        names=['ref','model'])
        frame = g.drop(columns=keys).set_index(['ref','model']).reindex(ix,fill_value=0).reset_index()
        for k in ['direction','decline','continued']:
            results.extend(compare(frame,[('local','pooled'),('local','region'),('region','pooled')],
                          k,**dict(zip(keys,key)),active_issues=g.ref.nunique()))
    a = pd.DataFrame(results)
    original = pd.read_csv(OUT/'decision-paths.csv')
    original = original[(original.area=='states') & (original.inputs=='archived') & original.season.isin(FOLDS)]
    original = original.rename(columns={'model':'forecast'}).set_index(keys).sort_index()
    fresh = a.query("model=='local' and baseline=='pooled' and metric=='direction'").set_index(keys).sort_index()
    assert original.index.equals(fresh.index)
    np.testing.assert_array_equal(original.n_rising,fresh.n)
    np.testing.assert_allclose(original.direction_rps,fresh.score)
    a.to_csv(OUT/'direction-value.csv',index=False)
    return a


def plot(a):
    b = a.query("forecast=='disease_blend' and model=='local' and baseline=='pooled'").set_index(
        ['target','season','metric'])
    ink,blue,green,grid = '#163143','#196792','#047563','#dce4e8'
    fig = plt.figure(figsize=(12,8.2))
    def note(y,line,size=10,bold=False):
        fig.text(.047,y,line,color=ink,fontsize=size,weight='bold' if bold else 'normal')
    note(.928,'After a rise, how much does a separate forecast for each state help?',17,True)
    note(.875,'We compared each state’s probabilities with the average for all rising states and DC on that Wednesday. Positive values favor local forecasts.',10)
    labels = [v+' '+name for v in NAMES.values() for name in ('admissions','ED share')]
    keys = [t for d in NAMES for t in (f'nhsn_{d}_admissions',f'nssp_{d}_proportion')]
    for j,(metric,title) in enumerate([('direction','Decline, slowdown or continued growth'),('decline','Decline alone')]):
        ax = fig.add_axes([.193+.409*j,.381,.358,.395])
        ax.set_title(title,color=ink,fontsize=12,weight='bold',pad=12)
        ax.set_ylim(5.5,-.5)
        ax.set_xlim(-10,47)
        ax.set_yticks(range(6),labels if not j else ['']*6)
        ax.set_xticks([-10,0,10,20,30,40],['−10%','0','10%','20%','30%','40%'])
        ax.tick_params(length=0,labelsize=10,pad=6,colors=ink)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',color=grid,lw=.75)
        ax.axvline(0,color=ink,lw=1.)
        for k,(s,color) in enumerate(zip(FOLDS,[blue,green])):
            for i,t in enumerate(keys):
                point = b.loc[t,s,metric]
                y = i-.145+.29*k
                ax.plot([-point.omit1_max,-point.omit1_min],[y,y],lw=2,color=color)
                ax.scatter(-point.change_pct,y,s=44,marker='o' if not k else 'D',color=color,zorder=3)
    fig.legend(handles=[Line2D([],[],marker=m,color=c,lw=2,label=label) for c,m,label in
        [(blue,'o','2024–25'),(green,'D','2025–26')]],loc='center',bbox_to_anchor=(.18,.302),ncol=2,frameon=False)
    fig.text(.342,.293,'Lines show the range after omitting any one issue. Some ranges fit inside a point.',fontsize=10,color=ink)
    note(.234,'Percent reduction in ranked probability score (left) and Brier score (right). Both measure probability error. Lower scores are better.',10,True)
    note(.197,'The second pair of reported weeks had to exceed the first by at least 10% and 5 admissions or 0.05 percentage points of ED visits.')
    note(.164,'We compared forecast weeks 2–3 with 0–1. Continued growth means the increase at least matched the previous gain. A smaller nonnegative')
    note(.131,'change counts as a slowdown. We used 4,096 paths per issue, with neural ranks and disease-specific blends of network and tree quantiles.')
    note(.098,'We held out each season from 2022–23 through 2025–26. Simulated preliminary histories predicted revised weekly admissions and ED.')
    note(.065,'Growth models also learned four recent weeks. RSV admission labels start Nov 2, 2024. Archived Wednesday reports retained gaps.')
    fig.savefig(OUT/'direction-value.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    plot(summarize())

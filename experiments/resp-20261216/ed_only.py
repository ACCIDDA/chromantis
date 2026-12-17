"""Stress test whole COVID admission paths when the archive has ED shares but no admissions."""
import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from fall import LEVELS, OUT, scores
from issue_uncertainty import compare
from strict import reference
from trajectory import metrics

PROBLEM = Problem.load('problems/us-covid-short-term-coverage.json')


def draws(panel,year,ref,age,earlier):
    dates = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    assert (np.diff(dates).astype(int)==7).all() and panel['locations'][-1]=='US'
    c,e = [list(panel['target_names']).index(k) for k in PROBLEM.targets]
    t = np.searchsorted(issued,ref-3)
    assert issued[t]==ref-3 and age>=0
    last = ref-7*(1+age)
    end = np.searchsorted(dates,last)
    assert dates[end]==last
    now = panel['asof_targets'][t,end-3:end+1,:,e]
    assert np.isfinite(now[:,-1]).all() and not np.isfinite(panel['asof_targets'][t,end+1:,:,e]).any()
    # Donor ED and all four admission labels must belong to the same training season.
    # Draw one national date for all states. Discard windows with missing counts.
    start = np.arange(4+age,len(dates)-3)
    labels = PROBLEM.fold_labels(dates)
    train = list(set(PROBLEM.training_folds)-{year})
    if earlier:
        train = [s for s in train if s<year]
    ok = np.isin(labels[start],train) & (labels[start-4-age]==labels[start]) & (labels[start+3]==labels[start])
    start = start[ok]
    hist = panel['targets'][start[:,None]-age+np.arange(-4,0),:,e]
    y = panel['targets'][start[:,None]+np.arange(4),:,c]
    keep = np.isfinite(hist).all((1,2)) & np.isfinite(y).all((1,2))
    start,hist,y = start[keep],hist[keep],y[keep]
    assert len(start)>40 and np.isin(labels[start[:,None]+np.arange(-4-age,4)],train).all()
    if earlier:
        assert (dates[start+3]<ref).all()
    # Use observed US ED trend for the selection. Locations without ED share
    # get only the national multiplier. No admission history enters a query.
    ed = np.log(hist+.001)
    obs = np.log(now+.001)
    delta = obs[None]-ed
    level = delta[:,-2:].mean(1)
    slope = level-delta[:,:2].mean(1)
    day = np.sin(np.pi*(dates[start]-ref).astype(int)/365.25)
    base = (level[:,-1]/.6)**2+(slope[:,-1]/.25)**2
    national = level[:,[-1]]
    local = np.where(np.isfinite(level),.5*(level+national),national)
    trend = (slope[:,-1]/.25)**2
    recent = 2*np.log(2)*(dates[start].max()-dates[start]).astype(int)/365.25
    for name,dist in [('all',np.zeros_like(day)),('calendar',(day/.45)**2),
                      ('trend',trend),('recent',recent),('recent_trend',recent+trend),
                      ('ed',base),('both',base+(day/.7)**2)]:
        w = np.exp(-.5*(dist-dist.min()))
        # Deterministic stratification gives equal-weight draws for all metrics.
        idx = np.searchsorted(w.cumsum()/w.sum(),(np.arange(512)+.5)/512)
        for power in ([0.,.5,1.] if name in ('ed','both') else [0.]):
            z = y[idx]*np.exp(power*local[idx,None])
            yield name+('_scaled'+str(power) if power else ''),np.floor(z+.5),dates[start[idx]]


def run():
    assert sha256(PROBLEM.panel)=='912d8c30b368e8b4f963dee8a6fc9d3339798f302b6f1e7bac3dcd0cb7cbeb97'
    panel = for_hub(load(PROBLEM.panel),'covid')
    weekly,paths,uncertainty = [],[],[]
    for year,earlier in [(PROBLEM.folds[0],False),(PROBLEM.folds[0],True),(PROBLEM.folds[1],True)]:
        with np.load(reference('covid',year,'archived')) as f:
            fixed = dict(f)
        np.testing.assert_array_equal(fixed['locations'],panel['locations'])
        # First 15 issues in each August-to-November window. In 2025 we
        # deliberately ignore available admissions. ED uses the real release age.
        actual = year=='2024-2025'
        assert ((fixed['age'][:15,0]<0)==actual).all()
        for i,ref in enumerate(fixed['dates'][:15,0]):
            age = fixed['age'][i,1,-1]
            for model,x,donor in draws(panel,year,ref,age,earlier):
                info = dict(model=model,season=year,earlier_only=earlier,ref=ref,ed_age=age,donors=len(np.unique(donor)))
                y = fixed['truth'][i,:,0]
                mask = fixed['mask'][i,:,0]
                q = np.quantile(x,LEVELS,axis=0).transpose(1,2,0)
                h,l = np.nonzero(mask)
                weekly.append(scores(np.floor(q[h,l]+.5),y[h,l],True).assign(**info,h=h,location=fixed['locations'][l]))
                full = mask.all(0)
                paths.append(metrics(x[:,:,full].transpose(2,0,1),y[:,full].T,True).assign(
                    **info,location=fixed['locations'][full]))
    for name,pieces in [('weekly',weekly),('paths',paths)]:
        d = pd.concat(pieces)
        d['area'] = np.where(d.location=='US','US','states')
        by = d.groupby(['season','earlier_only','area','model'])
        stat = by.mean(numeric_only=True).assign(n=by.size())
        stat.to_csv(OUT/f'covid-ed-only-{name}.csv')
        for (year,earlier),g in d.query("area=='states'").groupby(['season','earlier_only']):
            by = g.groupby(['ref','model'])
            issues = by.mean(numeric_only=True).assign(n=by.size()).reset_index()
            pairs = [(m,'all') for m in g.model.unique() if m!='all']
            for metric in (['wis','logwis'] if name=='weekly' else ['peak_wis','peak_week_rps','large_brier']):
                uncertainty.extend(compare(issues,pairs,metric,season=year,earlier_only=earlier))
        print(stat.xs('states',level='area').iloc[:,:3].round(3).to_string())
    pd.DataFrame(uncertainty).to_csv(OUT/'covid-ed-only-uncertainty.csv',index=False)


def plot():
    import matplotlib.pyplot as plt

    data = [pd.read_csv(OUT/f'covid-ed-only-{k}.csv').query("area=='states'").set_index(
        ['season','earlier_only','model']) for k in ('weekly','paths')]
    fig,axes = plt.subplots(1,3,figsize=(13,6.6))
    fig.subplots_adjust(top=.72,bottom=.26,left=.245,right=.97,wspace=.28)
    fig.text(.04,.91,'COVID admissions when only ED reports are available',fontsize=19,weight='bold',color='#18384a')
    fig.text(.04,.85,'Fifteen August–November issues in each season. The 2024 archive lacked admission histories. In 2025 we hid them for this test.',fontsize=11)
    rows = [('2024-2025',False),('2024-2025',True),('2025-2026',True)]
    labels = ['2024 test   /   2,992 tasks\n2022–24 and 2025–26 donors',
              '2024 test   /   2,992 tasks\n2022–24 donors only',
              '2025 test   /   3,060 tasks\n2022–25 donors only']
    for col,(ax,series,title) in enumerate(zip(axes,[data[0].wis,100*data[0].c90,data[1].peak_week_rps],
            ['Weekly WIS   ↓','90% coverage   (%)','Peak week score   ↓'])):
        for i,(k,desc,color) in enumerate([('all','Equal weights','#8396a9'),('recent','Recent weeks favored','#007c76'),
                                         ('ed','Similar US ED level and trend','#c55429')]):
            y = np.arange(3)*4+i
            v = [series.loc[s,t,k] for s,t in rows]
            ax.barh(y,v,height=.77,color=color,label=desc)
            for h,x in zip(y,v):
                ax.text(x,h,'  '+format(x,'.3f' if col==2 else '.1f'),va='center',fontsize=9)
        if col==1:
            ax.axvline(90,linestyle='--',color='#162336',lw=1)
        ax.set_xlim(0,[215,116,1.04][col])
        ax.set_ylim(10.6,-.6)
        ax.set_yticks([1,5,9],labels if col==0 else ['']*3)
        ax.tick_params(length=0,pad=9)
        ax.set_xticks([])
        ax.set_title(title,weight='bold',pad=9)
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.52,.8),frameon=False,ncol=3)
    fig.text(.04,.18,
        'Each draw uses one historical four-week block of revised admissions for all states and DC. Eligible blocks have complete counts and ED histories.\n'
        'Recency weights halve each year. ED matching uses the latest four archived US ED shares at the Wednesday cutoff. Neither method sees test admissions.\n'
        'The first row uses a later season. Lower scores are better. Coverage should be near 90%. Peak timing uses complete four-week windows only.\n'
        'These are stress tests. The pinned COVID Hub archive has no ensemble filings for the 15 dates in 2024.',va='top',fontsize=10,linespacing=1.5)
    fig.savefig(OUT/'covid-ed-only.png',dpi=165)


if __name__=='__main__':
    run()
    plot()

"""Use two successive declines in reported national COVID ED share to weight whole paths.

Pilot on 128 saved draws. Preserve every draw as a single object across
twelve weeks, 52 locations and both outcomes. The primary rule (soft) favors
steeper declines when the forecast is already falling but more slowly than
a damped continuation of the ED decline. Check whether the gain survives
omitting September 24, 2025. Repeat on models trained only on preceding
seasons. The same two test seasons informed this experiment.
"""
from itertools import product

import numpy as np
import pandas as pd

from fall import LEVELS, OUT, scores
from long_weights import FORWARD, P, bank, load, for_hub
from trajectory import metrics

STEM = 'covid-declines-'+('forward' if FORWARD else 'pilot')


def history(panel,f):
    issued = panel['issuance_dates'].astype('datetime64[D]')
    dates = panel['dates'].astype('datetime64[D]')
    ed = list(panel['target_names']).index(P.targets[1])
    assert panel['locations'][-1]==f['locations'][-1]=='US'
    for i,ref in enumerate(f['dates'][:,0]):
        lag = f['age'][i,1,-1]
        if f['age'][i,0,-1]!=0 or lag not in (0,1):
            continue
        row = np.searchsorted(issued,ref-3)
        j = np.searchsorted(dates,ref)
        assert issued[row]==ref-3 and dates[j]==ref and dates[j-1]==issued[row]-4
        available = panel['asof_targets'][row,:,-1,ed]
        assert not np.isfinite(available[j-lag:]).any()
        recent = available[j-lag-3:j-lag]
        if not np.all(recent>0):
            continue
        changes = np.diff(np.log(recent.astype(float)))
        if changes.max()<-.05:
            yield i,int(lag),changes.mean()


def weights(x,g):
    # One score per draw, based only on its national ED change from week 1 to week 4.
    a = np.log(x[:,3,1,-1].clip(min=1e-8)/x[:,0,1,-1].clip(min=1e-8))
    center = np.median(a)
    z = ((a-center)/max(a.std(),.1)).clip(-2,2)
    # Dampen weekly log growth by 20% each week. No added pressure when
    # the sampled paths already reflect the full projected decrease.
    shortfall = np.clip((center-g*(.8+.8**2+.8**3))/.25,0.,1.)
    soft = shortfall*np.clip(-center/.2,0.,1.)
    for name,k in [('unchanged',0.),('soft',soft),('half',soft/2),('strong',soft*1.5),
                   ('without_agreement',shortfall)]:
        w = np.exp(-z*k)
        yield name,w/w.sum()


def evaluate():
    panel = for_hub(load(P.panel),'covid')
    rows,trace,examples = [],[],{}
    for season,rate in product(P.folds,('base','slow')):
        f,draws = bank(season,rate)
        for i,lag,g in history(panel,f):
            ref = f['dates'][i,0]
            # Use one shared grid of quantile positions for all strengths.
            rng = np.random.default_rng([842,int(ref.astype(int))])
            n = draws.shape[2]
            u = (np.arange(n)+rng.random())/n
            for training,x in zip(('unchanged','smaller'),draws[:,i],strict=True):
                for model,w in weights(x,g):
                    ids = np.searchsorted(w.cumsum(),u)
                    if model=='unchanged':
                        np.testing.assert_array_equal(ids,np.arange(n))
                    meta = dict(season=season,issue=ref-3,rate=rate,training=training,model=model)
                    trace.append(dict(**meta,lag=lag,log_growth=g,effective=1/(w@w),unique=len(set(ids))))
                    # Select members before checking the availability of evaluation labels.
                    sample = x[ids]
                    if (model=='soft' and training=='smaller' and rate=='base' and
                            str(ref-3) in ('2025-01-29','2025-09-24')):
                        examples[season] = (ref-3,f['dates'][i],x,w,ids,f['truth'][i])
                    if not f['mask'][i].all():
                        continue
                    for c,t in enumerate(f['targets']):
                        y = f['truth'][i,:,c,:-1].T
                        pred = sample[:,:,c,:-1].transpose(2,0,1)
                        path = metrics(pred,y,c==0)
                        row = dict(**meta,target=t,n=len(y),**path.mean().to_dict())
                        q = np.quantile(pred,LEVELS,axis=1)
                        if c==0:
                            q = np.floor(q+.5)
                        sc = scores(q.reshape(len(LEVELS),-1).T,y.ravel(),c==0)
                        for label,sl in [('current',slice(1)),('early',slice(4)),('middle',slice(4,8)),('late',slice(8,12))]:
                            for k in ['wis','logwis','bias','c90']:
                                row[label+'_'+k] = sc[k].to_numpy().reshape(y.shape)[:,sl].mean()
                        rows.append(row)
    pd.DataFrame(trace).to_csv(OUT/f'{STEM}-trace.csv',index=False)
    a = pd.DataFrame(rows)
    keys = ['season','target','issue','model']
    assert a.groupby(keys).size().eq(4).all() and a.n.eq(51).all()
    a.to_csv(OUT/f'{STEM}-issues.csv',index=False)
    comparisons = []
    for (s,t),d in a.groupby(['season','target']):
        for k in ['current_wis','early_wis','middle_wis','late_wis','peak_week_rps',
                  'peak_wis','drop_brier','reversal_brier','large_brier','long_change_wis']:
            z = d.pivot_table(index='issue',columns='model',values=k)
            assert not z.isna().any().any()
            other = z.sum()-z
            drop = 100*(other.div(other.unchanged,axis=0)-1)
            for m in z.columns.drop('unchanged'):
                comparisons.append(dict(season=s,target=t,metric=k,model=m,issues=len(z),
                    score=z[m].mean(),reference=z.unchanged.mean(),change_pct=100*(z[m].sum()/z.unchanged.sum()-1),
                    omit1_min=drop[m].min(),omit1_max=drop[m].max(),
                    omit_september=drop[m].get(pd.Timestamp('2025-09-24'),np.nan)))
    pd.DataFrame(comparisons).to_csv(OUT/f'{STEM}-comparisons.csv',index=False)


    if not FORWARD:
        plot(examples)


def plot(examples):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink,blue,rust = '#142f46','#006b77','#b34c1f'
    fig,axes = plt.subplots(2,2,figsize=(12,9.3),sharex='col')
    fig.subplots_adjust(left=.103,right=.965,hspace=.16,wspace=.19,bottom=.26,top=.794)
    fig.text(.045,.936,'When emergency visits fall, should the forecast follow?',fontsize=19,weight='bold',color=ink)
    fig.text(.045,.89,'US COVID forecasts for the next 12 weeks. Thin lines show 36 of the same 128 paths. Each draw keeps one weight for both outcomes.',fontsize=10)
    for col,s in enumerate(P.folds):
        day,dates,x,w,ids,truth = examples[s]
        ax = axes[0,col]
        ax.set_title('Issued '+pd.Timestamp(day).strftime('%b %-d, %Y')+'   /   '+s,fontsize=12,weight='bold',pad=10,color=ink)
        assert x.shape==(128,12,2,52) and np.isclose(w.sum(),1)
        show = np.random.default_rng(968).choice(128,36,replace=False)
        for c in range(2):
            ax = axes[c,col]
            scale = .001 if c==0 else 100.
            a,y = x[:,:,c,-1]*scale,truth[:,c,-1]*scale
            for k in show:
                ax.plot(dates,a[k],lw=.83,color=blue,alpha=.12)
            ax.plot(dates,np.median(a,axis=0),lw=2.3,color=rust,ls='--')
            ax.plot(dates,np.median(a[ids],axis=0),lw=2.4,color=blue)
            ax.plot(dates,y,lw=2.2,color=ink,marker='o',ms=3.5)
            ax.set_ylim(bottom=0)
            ax.set_xticks(dates[::2],pd.DatetimeIndex(dates[::2]).strftime('%b %-d'))
            ax.grid(axis='y',color='#dce4e7',lw=.6)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,labelsize=9,pad=6)
            if col==0:
                ax.set_ylabel('Admissions (thousands)' if c==0 else 'Share of ED visits (%)',fontsize=11,labelpad=10)
    fig.legend(handles=[Line2D([],[],color=color,label=label,lw=2.5,ls=style) for color,label,style in
                        [(ink,'Revised outcomes','-'),(rust,'Original median','--'),(blue,'Reweighted median','-')]],
               loc='center',bbox_to_anchor=(.5,.185),ncol=3,frameon=False)
    fig.text(.045,.125,'We used archived reports from each Wednesday. After two US ED declines, we favored paths that fell faster if the model already predicted a decline.',fontsize=10)
    fig.text(.045,.092,'We fit a national GRU on the other three seasons of 2022–23 through 2025–26. It saw simulated preliminary reports, including smaller waves.',fontsize=10)
    fig.text(.045,.059,'It learned revised admissions and ED for four recent and twelve future weeks. Both examples use the 0.0005 learning rate and informed this pilot.',fontsize=10)
    fig.savefig(OUT/f'{STEM}.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    evaluate()

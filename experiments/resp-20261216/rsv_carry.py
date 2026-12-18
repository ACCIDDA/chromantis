"""Compare RSV replays to the last forecast made with current admissions.

The old forecast covers only 3 (or 2) of the 4 target dates. Separate
unchanged older forecasts from extrapolating into the uncovered weeks.
"""
import numpy as np
import pandas as pd

from fall import OUT, scores
from issue_uncertainty import compare
from rsv_frozen import CASES, MODELS, NET, PROBLEM, ROOT, result, rounded, trees
from rsv_mix import inputs, mixtures


def cache(season):
    fn = ROOT/f'{season}-weekly.npz'
    if not fn.exists():
        with np.load(ROOT/f'{season}-test.npz') as f:
            bank = dict(ix=f['ix'])
        for lag,tree in enumerate(trees(season),1):
            bank[f'tree{lag}'] = tree
            for name in MODELS:
                with np.load(result(CASES.index((season,name)))) as z:
                    bank[f'{name}{lag}'] = z[f'q{lag}']
        np.savez_compressed(fn,**bank)
    with np.load(fn) as f:
        return dict(f)


def extend(q,lag,drift):
    # Beyond h3 continue at half the median log growth over the last two steps.
    # Shrink unstable growth rates at small levels and bound each weekly factor.
    x = q[:,:,np.minimum(np.arange(4)+lag,3)]
    if drift:
        offset = np.array([5,.0005])[:,None]
        ratio = ((q[11,:,3]+offset)/(q[11,:,1]+offset)).clip(.25,4)
        x = x*ratio[:,None]**(np.maximum(0,np.arange(4)+lag-3)[None,:,None,None]/4)
    return rounded(x)


def losses(season):
    f,tree = inputs(season,'archived')
    z = cache(season)
    assert f['locations'][-1]=='US'
    age = f['age'][:,0,0]
    for name in MODELS:
        with np.load(NET/'paired'/name/f'rsv-{season}-archived.npz') as data:
            for k in ('dates','locations','targets'):
                np.testing.assert_array_equal(f[k],data[k])
            net = data['q']
        prior = mixtures(f,net,tree)['split']
        for lag in (1,2):
            observed = np.flatnonzero((age==lag)&(np.roll(age,lag)==0)&(np.arange(len(age))>=lag))
            for source,ix in [('observed',observed),('withheld',z['ix'])]:
                if not len(ix):
                    continue
                assert (age[ix-lag]==0).all()
                np.testing.assert_array_equal(f['dates'][ix,:4-lag],f['dates'][ix-lag,lag:])
                t,n = (tree[:,ix],net[:,ix]) if source=='observed' else (z[f'tree{lag}'],z[f'{name}{lag}'])
                old = prior[:,ix-lag]
                same = rounded((tree[:,ix-lag]+net[:,ix-lag])/2)
                equal = rounded((t+n)/2)
                damp = extend(old,lag,True)
                np.testing.assert_array_equal(damp[:,:,:4-lag],old[:,:,lag:])
                models = dict(tree=t,equal=equal,repeat=extend(old,lag,False),carry=damp,
                              same_weights=extend(same,lag,True),blend=rounded((damp+equal)/2))
                for k,q in models.items():
                    for c,target in enumerate(f['targets']):
                        i,h,l = np.nonzero(f['mask'][ix,:,c,:-1])
                        r = scores(q[:,i,h,c,l].T,f['truth'][ix[i],h,c,l],c==0)
                        by = r.assign(ref=f['dates'][ix[i],0],h=h).groupby(['ref','h'])
                        yield by.mean().assign(n=by.size(),season=season,source=source,lag=lag,
                                              target=target,network=name,model=k).reset_index()


def evaluate():
    d = pd.concat([frame for s in PROBLEM.folds for frame in losses(s)])
    by = d.groupby(['season','source','lag','target','ref','h','model'])
    assert by.size().eq(len(MODELS)).all() and by.n.nunique().eq(1).all()
    g = by.mean(numeric_only=True).reset_index()
    g.to_csv(OUT/'rsv-carry-issues.csv',index=False)
    tests = []
    for (s,lag,t),x in g[g.source=='withheld'].groupby(['season','lag','target']):
        for span,mask in [('all',x.h>=0),('overlap',x.h<4-lag),('extension',x.h>=4-lag)]:
            sub = x[mask]
            by = sub.groupby(['ref','model'])
            count = by.n.sum()
            idx = pd.MultiIndex.from_product([pd.date_range(x.ref.min(),x.ref.max(),freq='7D'),
                                              x.model.unique()],names=['ref','model'])
            for metric in ('wis','logwis'):
                if sub[metric].isna().all():
                    continue
                val = sub.assign(total=sub.n*sub[metric]).groupby(['ref','model']).total.sum()/count
                w = pd.DataFrame({metric:val,'n':count}).reindex(idx,fill_value=0).reset_index()
                pairs = [(k,'equal') for k in sub.model.unique() if k!='equal']
                for row in compare(w,pairs,metric,season=s,lag=lag,target=t,span=span):
                    tests.append(dict(row,issues=sub.ref.nunique()))
    pd.DataFrame(tests).to_csv(OUT/'rsv-carry-check.csv',index=False)
    return g


def plot(g):
    import matplotlib.pyplot as plt
    ink = '#19354b'
    colors = dict(tree='#ac5625',equal='#126c65',carry='#5145a2',same_weights='#5984aa')
    d = g[g.target.str.startswith('nhsn') & (g.lag==1)]
    fig,axes = plt.subplots(1,3,figsize=(13,7.2))
    fig.subplots_adjust(left=.081,right=.965,top=.72,bottom=.38,wspace=.33)
    fig.text(.045,.922,'RSV admissions   /   Should a late report change the forecast?',weight='bold',color=ink,fontsize=18)
    fig.text(.045,.862,'One missed release     •     State and DC weighted interval score (WIS) by lead     •     Lower is better',color=ink,fontsize=11)
    for pos,k,label in zip([.045,.187,.40,.67],colors,['Trees rerun','Equal blend rerun','Prior equal blend extended','Prior three-model blend extended']):
        fig.text(pos,.799,label,color=colors[k],weight='bold',fontsize=10.5)
    for ax,(source,season,title) in zip(axes,[('withheld','2024-2025','26 simulated delays  /  2024–25'),
                  ('withheld','2025-2026','41 simulated delays  /  2025–26'),
                  ('observed','2024-2025','2 actual delays  /  2024–25')]):
        data = d[(d.source==source)&(d.season==season)]
        for k,color in colors.items():
            a = data[data.model==k]
            y = (a.wis*a.n).groupby(a.h).sum()/a.n.groupby(a.h).sum()
            ax.plot(y.index,y.values,marker='o',color=color,lw=2,ms=4)
        ax.axvspan(2.5,3.25,color='#e9e9ef',zorder=-1)
        ax.set_title(title,fontsize=11,color=ink,pad=12,weight='bold')
        ax.set_xticks(range(4),['Now','+1','+2','+3'])
        ax.set_xlim(-.2,3.25)
        ax.grid(axis='y',color='#dce2e5',lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=10)
    fig.text(.045,.29,
        'We withheld all admissions and ED updates since the previous Wednesday. The right panel uses real delays after a current report, when older data could change.\n'
        'It excludes one consecutive delay in 2024–25 and the single eligible 2025–26 issue. The shaded week lies beyond the earlier forecast. We extended its quantiles\n'
        'using half the recent log growth of the median with limits for small counts. Equal blends average boosted change trees and a recurrent network using neighbors\n'
        'with or without US context. The three-model blend uses 25% trees, 37.5% network and 37.5% from the four-network RSV ensemble. Each fit used the other three\n'
        'seasons of 2022–23 through 2025–26, simulated preliminary inputs and revised labels. Only one training season supplied admissions. Scores average two learning\n'
        'rates and both spatial designs. The rerun uses the same fitted models and advances the input window by one week.',va='top',linespacing=1.5,fontsize=9.4,color=ink)
    fig.savefig(OUT/'rsv-carry.png',dpi=165)


if __name__=='__main__':
    plot(evaluate())

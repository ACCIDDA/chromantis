"""Attribute differences on the frozen fall admission tasks to groups and interval components."""
import numpy as np
import pandas as pd

from fall import LEVELS, MED, OUT, loss
from fall_inputs import REFERENCE, snapshots
from fall_tasks import benchmark, views
from seasons import POP


def parts(q,y):
    """The width cost plus penalties when the observation lies outside each interval."""
    lo,hi = q[:,:MED],q[:,MED+1:][:,::-1]
    med = q[:,MED]
    denom = len(LEVELS)
    width = 2*((hi-lo)*LEVELS[:MED]).sum(1)/denom
    high = (2*(lo-y[:,None]).clip(min=0).sum(1)+(med-y).clip(min=0))/denom
    low = (2*(y[:,None]-hi).clip(min=0).sum(1)+(y-med).clip(min=0))/denom
    value = loss(q,y)
    np.testing.assert_allclose(width+high+low,value,atol=1e-10)
    return pd.DataFrame(dict(wis=value,width=width,overprediction=high,underprediction=low,
        logwis=loss(np.log1p(q),np.log1p(y)),bias=med-y,mae=abs(med-y),
        c90=((q[:,2]<=y)&(y<=q[:,-3])).astype(float),width90=q[:,-3]-q[:,2]))


def analyze(disease,view):
    with np.load(benchmark(disease,view)) as f:
        use = f['mask'][:,:,0] & (f['locations']!='US')
        i,h,l = np.nonzero(use)
        loc = f['locations'][l]
        y = f['truth'][:,:,0][use]
        issue = f['dates'][i,0]-3
        end = f['dates'][i,h]
        parent,net = ('b7' if disease=='flu' else disease),REFERENCE[disease]
        pred = {k:f[k][:,:,:,0][:,use].T for k in ['submitted','half',parent,net]}
    large = POP.loc[loc].to_numpy()>=10_000_000
    buf = dict(states=np.ones(len(y),bool),large=large,small=~large,later=h>=2,
               latest_three=issue>=np.unique(issue)[-3])
    buf.update({f'h{k}':h==k for k in range(4)})
    buf.update({f'issue-{d}':issue==d for d in np.unique(issue)})
    buf.update({f'target-{d}':end==d for d in np.unique(end)})
    buf.update({f'state-{s}':loc==s for s in np.unique(loc)})
    pairs = [('half','submitted'),(parent,'submitted'),('half',parent),(net,parent)]
    if disease=='flu':
        pred['far'] = np.where((h>=2)[:,None],pred[net],pred['half'])
        pairs.append(('far','half'))
    for candidate,reference in pairs:
        a,b = pred[candidate],pred[reference]
        left,right = parts(a,y),parts(b,y)
        d = left-right
        # Average the two orders for swapping medians and offsets. This only
        # diagnoses the saved distributions, including clipping at zero.
        shift = a[:,[MED]]-b[:,[MED]]
        median_first = loss((b+shift).clip(min=0),y)-right.wis
        median_last = left.wis-loss((a-shift).clip(min=0),y)
        d['median_shift'] = (median_first+median_last)/2
        d['shape_shift'] = d.wis-d.median_shift
        for key,take in buf.items():
            omit = d.wis[~take].mean() if not take.all() else np.nan
            yield dict(disease=disease,view=view,model=candidate,baseline=reference,group=key,
                       n=take.sum(),model_wis=left.wis[take].mean(),baseline_wis=right.wis[take].mean(),
                       model_c90=left.c90[take].mean(),baseline_c90=right.c90[take].mean(),
                       contribution=d.wis[take].sum()/len(y),omit_delta=omit,
                       **{'delta_'+k:v for k,v in d[take].mean().items()})


def vintages(disease):
    """Replace only admission scoring labels, never model histories or weights."""
    view = views(disease)[-1]
    parent = 'b7' if disease=='flu' else disease
    with np.load(benchmark(disease,view)) as f:
        mask = f['mask'][:,:,0] & (f['locations']!='US')
        i,h,l = np.nonzero(mask)
        dates = f['dates'][i,h]
        observed = f['truth'][:,:,0][mask]
        pred = {k:f[k][:,:,:,0][:,mask].T for k in ['submitted','half',parent,REFERENCE[disease]]}
        eps = snapshots(disease,view)
        y = {'Dec16':observed}
        for lag in (1,2):
            early = np.full_like(observed,np.nan)
            for e in eps:
                np.testing.assert_array_equal(e['locations'],f['locations'])
                j = dates==np.datetime64(e['context_dates'][-lag])
                assert e['available'][-lag,0,l[j]].all() and not e['filled'].any()
                early[j] = e['values'][-lag,0,l[j]]
            np.testing.assert_array_equal(np.isfinite(early),dates<=dates.max()-7*lag)
            y[f'report{lag}'] = early
    for latest in range(3):
        use = dates<=dates.max()-7*latest
        for label,value in y.items():
            if not np.isfinite(value[use]).all():
                continue
            for name,q in pred.items():
                d = parts(q[use],value[use])
                yield dict(disease=disease,view=view,through=dates[use].max(),labels=label,model=name,
                           n=use.sum(),mean_label=value[use].mean(),**d.mean().to_dict())


def plot(d):
    import matplotlib.pyplot as plt
    covid = d.query("disease=='covid' and view=='thursday' and model=='half' and baseline=='submitted'").set_index('group')
    fig,axs = plt.subplots(1,2,figsize=(12,6.5))
    fig.subplots_adjust(left=.15,right=.95,bottom=.385,top=.735,wspace=.65)
    fig.text(.05,.91,'COVID-19 admissions    |    Where the equal blend lost ground',weight='bold',fontsize=16)
    fig.text(.05,.85,'Change in state and DC weighted interval score (WIS) from the actual filings. Negative values favor the blend.',fontsize=11)
    left = ['large','small','h0','h1','h2','h3']
    right = sorted(k for k in covid.index if k.startswith('target-'))
    for ax,keys,labels,title in [(axs[0],left,['10M or more','Under 10M','Current week','1 week ahead','2 weeks ahead','3 weeks ahead'],'By population and horizon'),
                                 (axs[1],right,[pd.Timestamp(k[7:]).strftime('%b %d') for k in right],'By target week ending')]:
        vals = covid.loc[keys,'delta_wis'].to_numpy()
        ax.barh(labels,vals,color=np.where(vals<0,'#17736d','#be5829'),height=.61)
        ax.axvline(0,color='#64748b',lw=1)
        for j,v in enumerate(vals):
            ax.text(v+np.sign(v)*.12,j,f'{v:+.2f}',ha='left' if v>0 else 'right',va='center',fontsize=10)
        ax.set_xlim(min(vals.min(),0)-1.3,max(vals.max(),0)+1.3)
        ax.set_title(title,fontsize=12,weight='bold',pad=12)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=10)
        ax.set_xticks([])
    fig.text(.05,.305,'918 state and DC forecasts, Nov 4 to Dec 9, 2026. WIS was 18.12 for the blend and 17.89 for the filings. Lower is better.',fontsize=10,weight='bold')
    fig.text(.05,.252,'The blend averages matching quantiles of six fixed models and a recurrent network using national trends. Fits used 2022–23 through\n'
        '2025–26, simulated preliminary histories (one model used revised histories), and revised admissions and emergency visit shares as labels.\n'
        'The network also reconstructed the previous four weeks. Actual filings include model changes and manual edits.\n\n'
        'Archived Wednesday inputs, with Nov 12 morning reports for the holiday. Outcomes as of Dec 16. The latest week had the least time\n'
        'for revisions. Each bar averages the tasks in its group. Population groups and horizons overlap.',fontsize=9.3,va='top',linespacing=1.38)
    fig.savefig(OUT/'covid-fall-errors.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    result = pd.DataFrame([r for disease in REFERENCE for view in views(disease) for r in analyze(disease,view)])
    result.to_csv(OUT/'fall-admission-errors.csv',index=False)
    table = pd.DataFrame([r for disease in REFERENCE for r in vintages(disease)])
    table.to_csv(OUT/'fall-admission-vintages.csv',index=False)
    plot(result)
    print(table.query("disease=='covid'").pivot(index=['through','labels','n'],columns='model',values='wis').round(3))

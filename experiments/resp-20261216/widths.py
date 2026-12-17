"""Freeze horizon-specific interval widths on archived out-of-fold errors before scoring fall 2026."""
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from blend_paths import margins
from coupling import tree_quantiles
from fall import MED, OUT, SCALES, loss, scale
from fall_inputs import SEASON
from fall_tasks import benchmark, views
from hub_weeks import GAP
from issue_uncertainty import compare
from refit import fixed_margins, weekly
from seasons import PAIRS, PROBLEM
from strict import DEST

CACHE = DEST.with_name('rp16-widths')
# The swaps are retrospective. The fit that forecasts 2024–25 uses 2025–26 in training.
# Only the last comparison uses no test season in training or in width selection.
CASES = [('2024-2025','2025-2026','2025-07-30'),('2025-2026','2024-2025','2026-07-29'),
         ('2025-2026',SEASON,'2026-10-07')]


def forecasts(disease,season,view='archived'):
    folder = DEST/'rv-s-r01' if disease=='rsv' else DEST
    path = benchmark(disease,view) if season==SEASON else folder/view/f'{disease}-{season}.npz'
    with np.load(path) as f:
        fixed = dict(f)
    if season!=SEASON:
        a,b = PAIRS[disease][:2]
        q = (fixed[a]+fixed[b])/2
        q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
        fixed['half'] = q
    if disease=='flu' and season!=SEASON:
        preds = margins(fixed,tree_quantiles(season,view))
        del preds['holiday_gaps']
    else:
        preds = fixed_margins(disease,fixed)
    return fixed,preds


def widths(panel,fixed,preds,season,cutoff):
    # Never use the evaluation truth panel or its availability mask to fit a width.
    dates = fixed['dates']
    issued = panel['issuance_dates'].astype('datetime64[D]')
    days = panel['dates'].astype('datetime64[D]')
    j = np.searchsorted(issued,np.datetime64(cutoff))
    assert str(issued[j])==cutoff
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    idx = np.searchsorted(days,dates)
    np.testing.assert_array_equal(days[idx],dates)
    eligible = (dates<=issued[j]-4) & (PROBLEM.fold_labels(dates.ravel()).reshape(dates.shape)==season)
    both = (fixed['age']==0).all(1)
    groups = dict(all=np.ones_like(both),fresh=both)
    if season=='2025-2026':
        gap = np.isin(dates[:,0].astype(str),GAP)
        assert gap.sum()==7
        groups['without_seven'] = ~gap[:,None]
    rows = []
    for c,target in enumerate(fixed['targets']):
        k = list(panel['target_names']).index(target)
        labels = panel['asof_targets'][j,:,:,k]
        assert not np.isfinite(labels[days>issued[j]-4]).any()
        for h in range(4):
            y = labels[idx[:,h]]
            for source,keep in groups.items():
                take = eligible[:,h,None] & keep & np.isfinite(y) & (fixed['locations']!='US')
                assert take.sum()>100
                for model,q in preds.items():
                    x = q[:,:,h,c][:,take].T
                    costs = [loss(scale(x,s,c==0),y[take]).mean() for s in SCALES]
                    rows.append(dict(target=target,h=h,forecast=model,source=source,scale=SCALES[np.argmin(costs)],
                                     n=take.sum(),issues=take.any(1).sum(),cutoff=panel['forecast_cutoff_utc'][j],
                                     last_label=dates[take.any(1),h].max()))
    return pd.DataFrame(rows)


def analyze(disease):
    panel = for_hub(load('data/processed/panel-coverage'+('-rsv' if disease=='rsv' else '')+'.npz'),
                    'flusight' if disease=='flu' else disease)
    rows,details,params = [],[],[]
    for train,test,cutoff in CASES:
        fixed,preds = forecasts(disease,train)
        meta = dict(calibration=train,season=test)
        factors = widths(panel,fixed,preds,train,cutoff)
        params.append(factors.assign(**meta))
        for view in views(disease) if test==SEASON else ['archived']:
            data,models = forecasts(disease,test,view)
            assert set(models)==set(preds)
            for name,q in models.items():
                for source in ['unscaled',*factors.source.unique()]:
                    adjusted = q.copy()
                    if source!='unscaled':
                        selected = factors[(factors.forecast==name)&(factors.source==source)]
                        for c,target in enumerate(data['targets']):
                            for h,s in selected[selected.target==target][['h','scale']].values:
                                a = q[:,:,int(h),c]
                                adjusted[:,:,int(h),c] = scale(a.T,s,c==0).T
                    np.testing.assert_array_equal(adjusted[MED],q[MED])
                    r,w = weekly(adjusted,data,dict(**meta,inputs=view,forecast=name,model=source))
                    rows.extend(r)
                    details.extend(w)
    CACHE.mkdir(exist_ok=True)
    pd.concat(params).to_csv(CACHE/f'{disease}-factors.csv',index=False)
    pd.concat(details).to_csv(CACHE/f'{disease}-issues.csv',index=False)
    pd.DataFrame(rows).to_csv(CACHE/f'{disease}-weekly.csv',index=False)


def plot(factors,scores):
    import matplotlib.pyplot as plt
    def select(df):
        return df[(df.forecast=='covid_admissions_half_ed') &
                  (df.target=='nhsn_covid_admissions') & (df.season==SEASON)]
    scale = select(factors).pivot(index='source',columns='h',values='scale')
    scale.loc['unscaled'] = 1.
    names = ['unscaled','all','without_seven','fresh']
    labels = ['Original intervals','All weeks','Omit seven gap weeks','Both feeds current']
    colors = ['#455567','#b94921','#0b7467','#365eaa']
    d = select(scores).query("inputs=='thursday' and group=='states'").set_index('model').loc[names]
    assert d.n.eq(918).all()
    fig,(a,b) = plt.subplots(1,2,figsize=(11.8,6),gridspec_kw={'width_ratios':[1,1.3]})
    fig.subplots_adjust(top=.76,bottom=.39,left=.075,right=.975,wspace=.68)
    fig.text(.04,.915,'COVID-19 admissions   /   A seven-week reporting gap changed the interval choice',weight='bold',fontsize=15)
    fig.text(.04,.855,'The median stays fixed. Each adjustment uses 2025–26 forecast errors available by October 7, 2026.',fontsize=11)
    a.set_title('Width relative to original',loc='left',fontsize=11,weight='bold',pad=12)
    for k,color in zip(names,colors):
        a.plot(range(4),scale.loc[k],color=color,marker='o',linewidth=2,markersize=5)
    a.set(xticks=range(4),xticklabels=['Current','1 week','2 weeks','3 weeks'],ylim=(.62,1.39))
    a.set_yticks([.7,.8,.9,1,1.1,1.2,1.3],['70%','80%','90%','100%','110%','120%','130%'])
    a.grid(axis='y',alpha=.2)
    a.spines[:].set_visible(False)
    a.tick_params(length=0,labelsize=9)
    b.set_title('Fall 2026 WIS   /   lower is better',loc='left',fontsize=11,weight='bold',pad=12)
    b.set(xlim=(17.27,18.98),ylim=(3.58,-.58))
    b.axvline(d.wis.iloc[0],linestyle=':',color=colors[0])
    b.text(18.82,-.57,'90% interval\ncoverage',fontsize=9,ha='center',va='bottom')
    for i,(label,color,row) in enumerate(zip(labels,colors,d.itertuples())):
        b.text(17.23,i,label,ha='right',va='center',fontsize=10,color=color)
        b.plot([d.wis.iloc[0],row.wis],[i,i],color=color,linewidth=2)
        b.scatter(row.wis,i,s=42,color=color)
        b.text(row.wis+.055,i,f'{row.wis:.2f}',va='center',fontsize=10)
        b.text(18.82,i,f'{row.c90:.1%}',ha='center',va='center',fontsize=10)
    b.axis('off')
    fig.text(.04,.275,'Calibration changes only the width at each horizon. The seven gap weeks ran from October 4 through November 15, 2025.\n'
             'The last row uses only state and issue pairs with current admissions and emergency department reports.',fontsize=9.5,linespacing=1.5)
    fig.text(.04,.06,'The six-model ensemble used 2022–23 through 2024–25 for calibration forecasts and added 2025–26 for the fall replay. Five models used simulated\n'
             'preliminary inputs and one used revised histories. All learned revised admissions and ED shares. Three also reconstructed recent weeks.\n'
             'Evaluation covers 918 state and DC forecasts from November 4 to December 9, 2026 with outcomes through December 12. Inputs are archived\n'
             'Wednesday reports except for the November 12 holiday update. The six issues informed model selection. This comparison is retrospective.',
             fontsize=9,linespacing=1.55,color='#314456')
    fig.savefig(OUT/'covid-intervals.png',dpi=175)
    plt.close(fig)


def rank():
    def read(k):
        return pd.concat([pd.read_csv(CACHE/f'{d}-{k}.csv') for d in PAIRS])
    data,issues = read('weekly'),read('issues')
    rows = []
    keys = ['calibration','season','target','inputs','forecast']
    for key,g in issues.groupby(keys):
        for metric in ['wis','logwis']:
            if g[metric].notna().all():
                pairs = [(m,'unscaled') for m in g.model.unique() if m!='unscaled']
                rows.extend(compare(g,pairs,metric,**dict(zip(keys,key))))
    tab = pd.DataFrame(rows)
    ref = data.query("group=='states'")
    check = tab.query("metric=='wis'").merge(ref,on=keys+['model','n'],validate='1:1')
    assert len(check)==(ref.model!='unscaled').sum()
    np.testing.assert_allclose(check.score,check.wis)
    factors = read('factors')
    factors.to_csv(OUT/'archived-widths.csv',index=False)
    plot(factors,data)
    data.to_csv(OUT/'archived-widths-scores.csv',index=False)
    tab.to_csv(OUT/'archived-widths-uncertainty.csv',index=False)
    print(tab.query("metric=='wis' and season==@SEASON").pivot(
        index=['target','forecast','inputs'],columns='model',values='change_pct').round(2).to_string())


if __name__=='__main__':
    if sys.argv[1]=='launch':
        for disease in PAIRS:
            analyze(disease)
    elif sys.argv[1]=='rank':
        rank()
    else:
        for disease in PAIRS:
            print(disease,CASES,'complete' if (CACHE/f'{disease}-weekly.csv').exists() else 'pending')

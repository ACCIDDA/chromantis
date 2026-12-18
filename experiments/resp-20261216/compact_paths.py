"""What changes when keeping 128 complete members from a 4,096-path forecast?

Reuse the same archived subset and its original member IDs. Either keep the
sample values or monotonically match their ranks to the full weekly forecast.
Use only the selected disease's forecast to transform that disease. Members
have no shared interpretation between independently fitted diseases.
"""
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blend_paths import margins, match_quantiles
from coupling import tree_quantiles
from ed_trees import forecasts
from fall import LEVELS, OUT
from gap_blend import combination
from refit import fixed_margins, path_scores, sampled_quantiles, weekly
from strict import reference

ROOT = Path('data/experiments')
STUDIES = dict(flu=('flu-delays','ed_paths'),covid=('covid-turns','random_trend'),rsv=('rsv-paths','changes'))
DATE = np.datetime64('2025-12-27')


def compact(x,q):
    # Only transform the value of the original member, retaining every week,
    # target and location. Original subset order breaks ties in integer counts.
    assert x.shape[1:]==(128,4,2,52)
    z = np.stack([match_quantiles(day.argsort(axis=0,kind='stable'),q[:,i]) for i,day in enumerate(x)])
    np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=1),q)
    return z


def history(disease,s,rate):
    study,key = STUDIES[disease]
    root = ROOT/('rp16-'+study)
    folder = root/'rises'/f'{s}-archived-{rate}'
    with np.load(reference(disease,s)) as data:
        f = dict(data)
    with np.load(folder/'examples.npz') as data:
        for k in ['dates','age','mask','truth','locations','targets']:
            np.testing.assert_array_equal(f[k],data[k])
        x = data[key]
        f.update({k:data[k] for k in ('past','member','seeds')})
        assert len(set(f['member']))==128 and len(f['seeds'])==8
    if disease=='flu':
        ref = margins(f,tree_quantiles(s,'archived'))
        tree = forecasts(s,'archived',f)
        q = tree['mix'].copy()
        for c,arm in enumerate(['both','ed']):
            with np.load(root/'paired'/f'{rate}.weekly.{arm}'/f'flu-{s}-archived.npz') as a:
                for k in ('dates','locations','targets'):
                    np.testing.assert_array_equal(a[k],f[k])
                q[:,:,:,c] = combination(f,ref,tree,a['q'])[:,:,:,c]
        name = 'new_weekly'
    else:
        f['half'] = (f[disease]+f['neighbors' if disease=='rsv' else 'national'])/2
        f['half'][:,:,:,0] = np.floor(f['half'][:,:,:,0]+.5)
        q = fixed_margins(disease,f)['half_admissions_neighbors_ed' if disease=='rsv' else 'covid_admissions_half_ed']
        name = 'common'
    prior = pd.read_csv(OUT/f'rp16-{study}-rises-weekly.csv')
    prior = prior.query("season==@s and rate==@rate and group=='states' and model==@name and inputs=='archived'")
    full = pd.read_csv(folder/'paths.csv.gz',parse_dates=['ref'])
    return x,q,f,full[full.model==key],prior


def example(disease,x,z,f):
    day, = np.where(f['dates'][:,0]==DATE)[0]
    assert f['mask'][day].all()
    member,h,l = np.indices((128,4,52)).reshape(3,-1)
    def y(draws,c):
        return draws[day,member,h,c,l]
    return pd.DataFrame(dict(disease=disease,issue=DATE-3,week_end=f['dates'][day,h],horizon=h,
        location=f['locations'][l],member=f['member'][member],path_seed=f['seeds'][f['member'][member]//512],
        admissions=y(z,0).astype(int),ed_percent=y(z,1)*100,
        original_admissions=y(x,0).astype(int),original_ed_percent=y(x,1)*100,
        observed_admissions=f['truth'][day,h,0,l].astype(int),observed_ed_percent=f['truth'][day,h,1,l]*100))


def evaluate(disease,s,rate):
    x,q,f,full,prior = history(disease,s,rate)
    z = compact(x,q)
    p = pd.concat([full.assign(model='full'),path_scores(x,f,dict(model='subset')),
                   path_scores(z,f,dict(model='matched'))],ignore_index=True)
    by = p.groupby(['ref','location','target'])
    assert by.model.nunique().eq(3).all() and by.size().eq(3).all() and by.rising.nunique().eq(1).all()
    rows = []
    for name,vals in [('subset',sampled_quantiles(x)),('full',q),('matched',sampled_quantiles(z))]:
        r,_ = weekly(vals,f,dict(model=name))
        rows.extend(r)
    w = pd.DataFrame(rows).query("group=='states'").set_index(['target','model'])
    cols = ['n','wis','c90']
    np.testing.assert_allclose(w.xs('full',level=1)[cols],prior.set_index('target').sort_index()[cols])
    g = p[p.location!='US'].groupby(['target','model'])
    stats = g[['peak_week_rps','peak_wis','direction_rps','large_brier','reversal_brier','change_wis']].mean()
    stats = stats.assign(windows=g.size(),rises=g.rising.sum()).join(w[cols])
    probs = ['decline_prob','continue_prob']
    pivot = p[(p.location!='US')&p.rising].pivot(index=['target','ref','location'],columns='model',values=probs)
    for m in ['subset','matched']:
        err = (pivot.xs(m,level=1,axis=1)-pivot.xs('full',level=1,axis=1)).abs().max(axis=1)
        stats.loc[(slice(None),m),'p90_probability_error'] = err.groupby('target').quantile(.90).reindex(
            stats.xs(m,level=1).index).values
    sample = example(disease,x,z,f) if s=='2025-2026' and rate=='base' else None
    return stats.assign(season=s,rate=rate).reset_index(),sample


def plot(data):
    fig,axes = plt.subplots(2,3,figsize=(12,8.3),sharex=True)
    fig.subplots_adjust(left=.075,right=.968,top=.806,bottom=.308,wspace=.27,hspace=.23)
    fig.text(.05,.925,'North Carolina   /   Four weeks from the December 24, 2025 forecast',fontsize=17,weight='bold')
    fig.text(.05,.877,'Within each disease, follow a color across both panels to see one joint draw. Black dots show revised outcomes.',fontsize=10.7)
    for i,(disease,title) in enumerate([('flu','Flu'),('rsv','RSV'),('covid','COVID-19')]):
        d = data[(data.location=='NC')&(data.disease==disease)]
        axes[0,i].set_title(title,weight='bold',pad=11)
        for j,key in enumerate(['admissions','ed_percent']):
            ax = axes[j,i]
            table = d.pivot(index='member',columns='horizon',values=key)
            assert table.shape==(128,4)
            ax.plot(table.values.T,color='#8799ab',lw=.65,alpha=.18)
            for m,color in zip(d.member.unique()[:3],['#087e74','#ce5d21','#6857b3'],strict=True):
                ax.plot(table.loc[m].values,lw=2,color=color)
            truth = d.groupby('horizon')['observed_'+key].first()
            ax.plot(truth.values,color='#162633',marker='o',ms=5,lw=1.9,ls='--')
            ax.set_xticks(range(4),['Dec 27','Jan 3','Jan 10','Jan 17'])
            ax.set_ylim(bottom=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.grid(axis='y',color='#e2e7ed')
            ax.set_axisbelow(True)
            if not i:
                ax.set_ylabel(['Hospital admissions','Share of ED visits (%)'][j])
    fig.text(.05,.231,
        'Each panel shows 128 paths, with the first three highlighted. Their weekly ranks were mapped to the 23 quantiles of the full 4,096 draws.\n'
        'Models trained on 2022–23 through 2024–25 with simulated preliminary reports, except one COVID model trained with revised histories.\n'
        'They learned revised admissions and ED shares, excluding RSV admissions before mandatory reporting. The replay used archived Wednesday inputs.\n'
        'Flu paths use a holiday network trained with ED delays and weekly values from neural and tree forecasts. RSV paths use a neighbor network,\n'
        'blended with four neural models for weekly admissions. COVID paths use national trends, historical continuations and extra trend uncertainty.\n'
        'Six neural models set weekly COVID admissions and blend with the national network for ED. Each disease was sampled separately.',
        fontsize=9.3,linespacing=1.42,va='top')
    fig.savefig(OUT/'compact-trajectories.png',dpi=165)


if __name__=='__main__':
    results,samples = [],[]
    for case in product(STUDIES,['2024-2025','2025-2026'],['base','slow']):
        scores,example_rows = evaluate(*case)
        results.append(scores)
        if example_rows is not None:
            samples.append(example_rows)
    pd.concat(results).to_csv(OUT/'compact-comparison.csv',index=False)
    data = pd.concat(samples,ignore_index=True)
    assert not data.duplicated(['disease','member','location','horizon']).any()
    data.to_csv(OUT/'compact-trajectories.csv.gz',index=False)
    plot(data)

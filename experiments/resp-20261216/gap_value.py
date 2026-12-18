"""Where did the gain over the equal neural blends come from?

Partition matched tasks by report age before any retrospective fills. Compare
against replacing only late forecasts with the very same pooled trees used by
the challenger. The partition accounts for loss differences on observed tasks.
The timing of outages differs by year, so this is not a causal effect of delay.
"""
from itertools import product
import sys

import numpy as np
import pandas as pd

from fall import OUT,scores
from issue_uncertainty import compare
from shortlist import PROBLEM,PILOT,FRESH,candidates

FOCUS = dict(flu='gap_blend',rsv='rsv_short_gap',covid='scaled_quarter')
PARTS = ['both_current','ed_gap','one_late','longer','absent']


def matched(disease,season,study,view,check):
    f,m = candidates(disease,season,view,study)
    assert f['locations'][-1]=='US'
    for c,target in enumerate(f['targets']):
        i,h,l = np.nonzero(f['mask'][:,:,c,:-1])
        a,e = f['age'][i,:,l].T
        rising = np.isfinite(f['past'][i,c,l])
        y = f['truth'][i,h,c,l]
        tree = 'scaled_trees' if disease=='covid' else 'tree'
        x = {k:scores(m[name][:,i,h,c,l].T,y,c==0) for k,name in
             [('equal','half'),('tree',tree),('candidate',FOCUS[disease])]}
        # One choice per location and issue across all horizons, before scoring.
        # Copy the cell losses to avoid rounding the original forecasts again.
        for key,late in [('admission_rule',a!=0),('either_rule',(a!=0)|(e!=0))]:
            x[key] = x['equal'].copy()
            x[key].loc[late] = x['tree'].loc[late]
        if check is not None:
            for key,name in [('equal','half'),('candidate',FOCUS[disease]),('tree',tree)]:
                ref = check.loc[season,view,target,name]
                assert ref.n==len(i)
                np.testing.assert_allclose(ref.wis,x[key].wis.mean())
        strata = np.select([(a==0)&(e==0),(a==0)&(e!=0),a==1,a>1,a<0],PARTS,default='unknown')
        assert 'unknown' not in strata
        for label,take in [('all',i>=0),('h0',h==0),('h23',h>=2),('rise_h23',(h>=2)&rising)]:
            for group in ['all',*PARTS,'admission_current']:
                keep = take if group=='all' else take & ((a==0) if group=='admission_current' else strata==group)
                if not keep.any():
                    continue
                for key,d in x.items():
                    by = d.loc[keep].groupby(f['dates'][i[keep],0])
                    yield by.mean().assign(n=by.size(),disease=disease,season=season,target=target,study=study,
                                           inputs=view,model=key,group=group,window=label).rename_axis('ref').reset_index()


def evaluate(fresh):
    frames = []
    for disease in FOCUS:
        pilot = disease=='rsv' and not fresh
        study = (PILOT if pilot else FRESH)[disease]
        file = OUT/f"{disease}-shortlist-{'pilot' if pilot else 'confirmation'}.csv"
        check = None
        if file.is_file():
            check = pd.read_csv(file).query("group=='states'").set_index(['season','inputs','target','model']).sort_index()
        for s,v in product(PROBLEM.folds,('archived','reported')):
            frames.extend(matched(disease,s,study,v,check))
    d = pd.concat(frames,ignore_index=True)
    keys = ['disease','season','target','study','inputs','window']
    summary,tests = [],[]
    for key,df in d.groupby(keys):
        info = dict(zip(keys,key))
        den = df.query("group=='all' and model=='equal'")
        total = (den.wis*den.n).sum()
        for group,g in df.groupby('group'):
            assert g.groupby('ref').n.nunique().eq(1).all()
            n = g.groupby('model').n.sum()
            assert n.nunique()==1
            cols = ['wis','logwis','c50','c90','below','above','width90','bias']
            stats = g[cols].mul(g.n,axis=0).groupby(g.model).sum(min_count=1).div(n,axis=0)
            gain = 100*n*(stats.loc['equal','wis']-stats.wis)/total
            summary.append(stats.assign(**info,group=group,n=n,issues=g.ref.nunique(),points_saved=gain).reset_index())
            if group!='all' or g.ref.nunique()<=5:
                continue
            ix = pd.MultiIndex.from_product([pd.date_range(g.ref.min(),g.ref.max(),freq='7D'),stats.index],names=['ref','model'])
            block = g.set_index(['ref','model'])[['n','wis','logwis']].reindex(ix,fill_value=0).reset_index()
            assert block.n.sum()==g.n.sum()
            for metric in ('wis','logwis'):
                if block[metric].notna().all():
                    pairs = [('candidate',k) for k in stats.index if k!='candidate']
                    tests.extend(dict(row,issues=g.ref.nunique()) for row in compare(block,pairs,metric,**info))
    result = pd.concat(summary,ignore_index=True)
    group = result.pivot(index=keys+['model'],columns='group',values='points_saved')
    np.testing.assert_allclose(group[PARTS].sum(axis=1),group['all'],atol=1e-8)
    stem = 'gap-value-'+('confirmation' if fresh else 'pilot')
    result.to_csv(OUT/f'{stem}.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{stem}-uncertainty.csv',index=False)
    print(group.query("inputs=='archived' and window=='all' and model=='candidate'").round(2).to_string())
    plot(stem)


def plot(stem):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    stats = pd.read_csv(OUT/f'{stem}-uncertainty.csv')
    d = stats.query("inputs=='archived' and metric=='wis' and window=='all'")
    ink,grey,teal = '#1c344c','#65758a','#047764'
    fig,axes = plt.subplots(1,2,figsize=(13.8,8.3))
    fig.subplots_adjust(left=.163,right=.965,top=.734,bottom=.332,wspace=.18)
    fig.text(.045,.924,'How much accuracy do we gain beyond a backup for late reports?',
             weight='bold',fontsize=18,color=ink)
    fig.text(.045,.866,'Reduction in weighted interval score (WIS) across 50 states and DC for the same candidate against two baselines. Higher is better.',
             fontsize=11,color=ink)
    fig.text(.045,.809,'●   Versus the original equal neural blend',fontsize=11,weight='bold',color=grey)
    fig.text(.398,.809,'●   Versus that blend using trees if either report is late or missing',fontsize=11,weight='bold',color=teal)
    rows = list(product(FOCUS,PROBLEM.folds))
    for ax,kind,title in zip(axes,['nhsn','nssp'],['Admissions','Emergency department visit share']):
        ax.set_title(title,loc='left',weight='bold',color=ink,fontsize=12,pad=12)
        ax.axvline(0,lw=.95,color=ink)
        for i,(pathogen,s) in enumerate(rows):
            g = d[(d.disease==pathogen)&(d.season==s)&d.target.str.startswith(kind)].set_index('baseline')
            assert len(g)==4 and g.score.nunique()==1
            old,new = -g.loc[['equal','either_rule'],'change_pct']
            ax.plot([old,new],[i-.086,i+.086],color='#bac9d1',linewidth=1.6)
            for value,dy,color in [(old,-.086,grey),(new,.086,teal)]:
                ax.scatter(value,i+dy,color=color,s=47,zorder=3)
                left = (value==new)
                offset = 1.25 if kind=='nhsn' else .75
                ax.text(value+(-offset if left else offset),i+dy,f'{value:.1f}%',color=color,
                        ha='right' if left else 'left',va='center',weight='bold',fontsize=9.5)
        for y in (1.5,3.5):
            ax.axhline(y,color='#dae2e8',lw=.8)
        ax.set_ylim(len(rows)-.45,-.55)
        ax.set_yticks(range(len(rows)),[f"{k.upper()}   {s[:4]}–{s[-2:]}" for k,s in rows] if kind=='nhsn' else [])
        ax.set_xlim((-12,70) if kind=='nhsn' else (-7,38))
        ax.set_xticks([0,20,40,60] if kind=='nhsn' else [0,10,20,30])
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.grid(axis='x',color='#dae2e8',lw=.65)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8,labelsize=10)
    notes = [
        'We held out each season shown, trained on the other three of 2022–23 through 2025–26 and replayed archived Wednesdays at horizons 0–3. Training used simulated',
        'early reports and revised admission and ED labels. RSV admissions start November 2024. Both reports were rarely current together during 2024–25.',
        'Original blends give equal weight to the earlier networks and the holiday network for flu, the neighbor GRU for RSV or the national GRU for COVID.',
        'Flu keeps that admissions blend when current and uses trees with delay-trained networks for gaps. ED uses half trees and a quarter each B7 and a delay-trained network.',
        'RSV combines a neighbor and national GRU with trees and, for current admissions, the earlier networks. COVID uses 25% trees with six networks for current admissions,',
        'trees during admission gaps and more tree weight at longer ED leads. Report delays cluster in time. These retrospective comparisons include only two held-out winters.']
    for j,line in enumerate(notes):
        fig.text(.045,.233-.032*j,line,fontsize=9.1,color=ink)
    fig.savefig(OUT/f'{stem}.png',dpi=160)


if __name__=='__main__':
    evaluate('confirmation' in sys.argv)

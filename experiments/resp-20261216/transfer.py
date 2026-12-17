"""Compare pretraining sources across equal tuning budgets on the already scored flu forecasts."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from issue_uncertainty import compare, OUT

HERE = Path(__file__).parent
KEYS = ['season','inputs','target']
LABELS = {
    'modern_pair':'Extra modern training',
    'lab_pair':'ILI + positivity',
    'matched_lab_pair':'ILI + positivity, matched',
    'matched_rate_pair':'ILI + FluSurv-NET, matched',
    'winter_pair':'Single winter wave',
    'varied_pair':'Varied wave shapes',
    'async_pair':'Varied shapes and state timing',
}


def summarize(study):
    root = Path('data/experiments')/study/'paired'
    spec = json.loads((HERE/f'{study}.json').read_text())
    names = list(spec['candidates'])
    arms = list(dict.fromkeys(name.split('.')[-1] for name in names))
    assert arms[0]=='none'
    trials = [(rate,steps) for rate in ['base','slow'] for steps in [200,600]]
    expected = {f'{r}.{n}.{a}' for r,n in trials for a in arms[1:]} | {'base.none','slow.none'}
    assert len(expected)==len(names) and expected==set(names)
    contrasts = [(a,'none') for a in arms[1:]] + [(a,'modern_pair') for a in arms[2:]]
    contrasts += [(arms[-1],arms[-2]),(arms[-2],arms[-3])]

    def read(file):
        d = pd.concat(pd.read_csv(root/name/f'{file}.csv',dtype={'kind':str}) for name in names)
        assert set(d.name)==expected
        d['model'] = d.name.str.split('.').str[-1]
        return d

    issues = read('issues').query("kind=='mixture'").copy()
    by = issues.groupby(KEYS+['ref'])
    assert by.name.nunique().eq(len(names)).all() and by.size().eq(len(names)).all()
    assert by.n.nunique().eq(1).all()
    for metric in ('wis','logwis'):
        issues[metric] = issues[metric+'_sum']/issues.n
    # Average losses, not predictive quantiles. Each rate gets equal weight. No-pretraining
    # fits have no duration parameter, so they enter once per rate.
    mean = issues.groupby(KEYS+['model','ref'])[['n','wis','logwis']].mean().reset_index()
    rows = []
    for key,g in mean.groupby(KEYS):
        for metric in ('wis','logwis'):
            if g[metric].notna().all():
                rows.extend(compare(g,contrasts,metric,**dict(zip(KEYS,key))))
    results = pd.DataFrame(rows)

    raw = read('scores').query("group=='states'")
    assert not raw.duplicated(KEYS+['name','kind']).any()
    seed_names = list(map(str,spec['seeds']))
    # For each seed, average the paired difference across tuning settings before taking its SD.
    extra = []
    for row in results.itertuples():
        subset = raw[(raw.season==row.season)&(raw.target==row.target)&(raw.inputs==row.inputs)]
        scores = subset.pivot(index='name',columns='kind',values=row.metric)
        def matrix(arm):
            keys = [f'{r}.{steps}.{arm}' if arm!='none' else f'{r}.none' for r,steps in trials]
            return scores.loc[keys,['mixture',*seed_names]].to_numpy()
        outcome,control = matrix(row.model),matrix(row.baseline)
        np.testing.assert_allclose([outcome[:,0].mean(),control[:,0].mean()],[row.score,row.reference_score])
        delta = outcome-control
        seeds = delta[:,1:].mean(0)
        extra.append(dict(settings_better=(delta[:,0]<0).sum(),seeds_better=(seeds<0).sum(),
                          mean_seed_delta=seeds.mean(),sd_seed_delta=seeds.std(ddof=1)))
    results = pd.concat([results,pd.DataFrame(extra)],axis=1)
    results.to_csv(OUT/f'{study}-transfer.csv',index=False)
    return results,arms[1:]


def plot(study,results,arms):
    d = results.query("inputs=='archived' and metric=='wis' and baseline=='none'")
    fig,axes = plt.subplots(1,2,figsize=(12,6.3),sharex=True)
    fig.subplots_adjust(left=.245,right=.975,bottom=.37,top=.78,wspace=.12)
    fig.text(.035,.91,'Does pretraining improve four-week flu forecasts?',fontsize=18,weight='bold')
    fig.text(.035,.857,'Change in weekly weighted interval score versus no pretraining. Lower is better. Each dot averages the same two learning rates.',fontsize=10)
    for j,(ax,target,title) in enumerate(zip(axes,['nhsn_flu_admissions','nssp_flu_proportion'],
                                                    ['State and DC admissions','Emergency department visit shares'])):
        ax.set_title(title,fontsize=11,weight='bold',pad=9)
        ax.axvline(0,color='#627387',lw=1)
        for i,(season,g) in enumerate(d[d.target==target].groupby('season')):
            g = g.set_index('model').loc[arms]
            color = ['#156f75','#b65023'][i]
            y = np.arange(len(arms))+(i-.5)*.31
            ax.hlines(y,g.block_p05,g.block_p95,lw=2,color=color,alpha=.6)
            ax.scatter(g.change_pct,y,color=color,s=36,label=season[:4]+'–'+season[-2:])
        ax.set_yticks(range(len(arms)),[LABELS[a] for a in arms] if j==0 else [])
        ax.set_ylim(len(arms)-.5,-.5)
        ax.xaxis.set_major_formatter('{x:g}%')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=9)
        ax.grid(axis='x',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.025,.296),ncol=2,frameon=False)
    fig.text(.29,.286,'Lines span the middle 90% of 5,000 resamples of four-week issue blocks with all states together.',fontsize=9)
    more = ('Pretraining predicted historical influenza-like illness (ILI) and test positivity or hospital surveillance rates before August 2022. Matched rows use\n'
            'the same 1,437 state-weeks. Extra modern training used the fitting seasons instead.' if study.endswith('sources') else
            'Pretraining predicted paired synthetic signals with a single winter wave, early, late or double waves, or added timing differences across states.\n'
            'Extra modern training used the fitting seasons instead.')
    fig.text(.035,.226,more+' Each pretraining source received 200 and 600 updates at both rates.\n'
             'After discarding the temporary heads, the holiday MLP learned from simulated preliminary reports and revised admissions and ED shares for four recent\n'
             'and four future weeks. Each fit used the other three seasons of 2022–23 through 2025–26. Each setting mixed eight fits. Scores use archived Wednesday\n'
             'reports with missing inputs left unavailable in the indicated season. Averages are across scores from each setting.',fontsize=9,va='top',linespacing=1.48)
    fig.savefig(OUT/f'{study}-transfer.png',dpi=160)


if __name__=='__main__':
    study = sys.argv[1]
    assert study in ('rp16-flu-sources','rp16-flu-waves')
    results,arms = summarize(study)
    plot(study,results,arms)
    print(results.query("metric=='wis' and inputs=='archived' and baseline=='none'")[
        ['target','season','model','change_pct','omit4_min','omit4_max','settings_better','seeds_better']].round(2).to_string(index=False))

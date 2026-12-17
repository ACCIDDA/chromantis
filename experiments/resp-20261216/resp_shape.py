"""Compare direction and peak scores on the same GRU draws with different weekly quantiles."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from issue_uncertainty import OUT, compare
from outage_switch import ages

ROOT = Path('data/experiments')


def paired(study):
    root = ROOT/('rp16-'+study)
    paths = pd.read_csv(root/'paths.csv.gz').query("location!='US' and season!='2026-2027'")
    weeks = pd.read_csv(root/'issues.csv.gz').query("season!='2026-2027'")
    rows = []
    for (season,target,inputs),g in paths.groupby(['season','target','inputs']):
        disease = target.split('_')[1]
        known = ages(disease,season).set_index('ref')
        issues = weeks[(weeks.season==season)&(weeks.target==target)&(weeks.inputs==inputs)]
        models = sorted(g.model.unique())
        assert not g.duplicated(['model','ref','location']).any()
        assert g.groupby(['ref','location']).model.nunique().eq(len(models)).all()
        assert g.direction_rps.notna().eq(g.rising).all()
        assert g.groupby(['ref','location']).rising.nunique().eq(1).all()
        pairs = [(m,b) for m in models for b in ('parent','half','gap_gru') if m!=b]
        measurements = ['wis','peak_week_rps','peak_wis','large_brier','direction_rps','change_wis']
        if target.startswith('nhsn_'):
            measurements += ['logwis','peak_logwis']
        for metric in measurements:
            if metric in ('wis','logwis'):
                d = issues[issues.model.isin(models)][['ref','model',metric,'n']]
            else:
                by = g.dropna(subset=[metric]).groupby(['ref','model'])
                d = by[metric].mean().to_frame().assign(n=by.size()).reset_index()
            refs = pd.date_range(known.index.min(),known.index.max(),freq='7D').strftime('%Y-%m-%d')
            assert d.ref.isin(refs).all()
            idx = pd.MultiIndex.from_product([refs,models],names=['ref','model'])
            full = d.set_index(['ref','model']).reindex(idx,fill_value=0).reset_index()
            current = full.ref.map(known.age)==0
            months = pd.to_datetime(full.ref).dt.month
            for period,take in [('all',full.n>0),('current_admissions',current),
                                ('current_oct_may',current & months.isin([10,11,12,1,2,3,4,5]))]:
                z = full.assign(n=full.n.where(take,0))
                n = z[z.n>0].ref.nunique()
                if n<5:
                    continue
                for row in compare(z,pairs,metric,season=season,target=target,inputs=inputs,period=period):
                    rows.append(dict(row,issues=n))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/f'{study}-shape.csv',index=False)
    print(result.query("inputs=='archived' and model=='outages-7' and baseline=='half' and period=='current_admissions'").pivot(
        index=['target','season'],columns='metric',values='change_pct').round(2).to_string())


def example():
    import matplotlib.pyplot as plt

    root = ROOT/'rp16-resp-trees'/'covid-2025-2026'
    with np.load(root/'archived-paths.npz') as f,np.load(root/'archived-weekly.npz') as q:
        i, = np.flatnonzero(f['dates'][:,0]==np.datetime64('2025-08-30'))
        dates = pd.DatetimeIndex(f['dates'][i])
        names = ['half','outages-7']
        fig,axes = plt.subplots(2,2,figsize=(12,8.7),sharex=True,sharey='row')
        fig.subplots_adjust(top=.79,bottom=.23,left=.105,right=.975,hspace=.19,wspace=.09)
        fig.text(.055,.925,'COVID emergency visits at the summer turn',weight='bold',fontsize=20,color='#123451')
        fig.text(.055,.868,'Issued August 27, 2025    /    Each color follows the same neural draw in all four panels. Black shows the revised share.',fontsize=11)
        for col,(name,heading) in enumerate(zip(names,['Equal neural blend','Pooled trees trained with gaps'])):
            axes[0,col].set_title(heading,weight='bold',pad=12,fontsize=13)
            paths = f[name][i,:,:,1]*100
            middle = q[name][11,i,:,1]*100
            for row,loc in enumerate(['US','NC']):
                ax = axes[row,col]
                l = list(f['locations']).index(loc)
                assert f['mask'][i,:,1,l].all() and np.isfinite(f['past'][i,1,l])
                for k in range(20):
                    color = ['#068c89','#ab51a4','#4b74b9','#cb6c1e'][k] if k<4 else '#d4dee4'
                    ax.plot(dates,paths[k,:,l],color=color,zorder=3 if k<4 else 1,lw=1.7 if k<4 else .85)
                ax.plot(dates,middle[:,l],ls='--',lw=1.6,color='#455669',zorder=4)
                ax.plot(dates,f['truth'][i,:,1,l]*100,'o-',lw=2.6,ms=5,color='#091725',zorder=5)
                ax.set_xticks(dates,dates.strftime('%b %d'))
                ax.grid(axis='y',alpha=.17)
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0,pad=7)
                if col==0:
                    ax.set_ylabel(['US  /  ED visits (%)','North Carolina  /  ED visits (%)'][row])
        fig.text(.055,.154,
            'The dashed line is the weekly median. Each panel shows 20 of 4,096 trajectories. The left uses equal weights on a six-model ensemble and a national\n'
            'recurrent network. The right uses seven-leaf trees trained to predict changes, with reports hidden in 25% of training examples. Both use trajectory\n'
            'ranks from a national COVID recurrent network trained with 8% interruptions and historical matches. Models learned from 2022–23 through 2024–25\n'
            'with revised admission and ED labels. Training histories used simulated preliminary reports or revised values. Archived Wednesday gaps stayed missing.',
            fontsize=9.6,va='top',linespacing=1.45)
        fig.savefig(OUT/'covid-tree-paths.png',dpi=165)


if __name__=='__main__':
    paired(sys.argv[1])
    if sys.argv[1]=='resp-trees':
        example()

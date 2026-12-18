"""Summarize existing 2026 scores for whole neural draws versus pooled tree forecasts."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd

from issue_uncertainty import compare

OUT = Path('output/resp-20261216')
CASES = [('Flu','base.weekly.ed','tree'),('RSV','base.near.original','tree'),
         ('COVID','growth.base.paths.changes.admissions','scaled_trees')]


def results():
    for disease,primary,tree in CASES:
        def load(kind):
            return pd.read_csv(OUT/f'rp16-{disease.lower()}-refit-{kind}.csv').query("inputs=='archived'")
        w,p,m,dates = map(load,['weekly','paths','matched-paths','issues'])
        for target,d in dates.groupby('target'):
            for rate in ['base','slow']:
                template = primary.replace('base',rate)
                name = 'draws.'+template
                row, = compare(d,[(name,tree)])
                row.update(disease=disease,signal='Admissions' if target.startswith('nhsn') else 'ED',
                           target=target,rate=rate)
                a = p[(p.target==target)&(p.area=='states')&(p.model==template)]
                b = m[(m.target==target)&(m.area=='states')&(m.template==template)&
                      (m.margin==tree)&(m.ordering=='intact')]
                assert a.n.item()==b.n.item() and a.n_rising.item()==b.n_rising.item()
                row.update(windows=a.n.item(),rising=a.n_rising.item())
                for metric in ('peak_week_rps','peak_wis','reversal_brier','direction_rps'):
                    x,y = a[metric].item(),b[metric].item()
                    row[metric],row['tree_'+metric] = x,y
                    row[metric+'_pct'] = 100*(x/y-1)
                for g in ['states','h0','later','US']:
                    q = w[(w.target==target)&(w.group==g)].set_index('model')
                    assert q.loc[name,'n']==q.loc[tree,'n']
                    row[g+'_n'] = q.loc[name,'n']
                    for metric in ['wis','logwis','bias','c50','c90']:
                        x,y = q.loc[name,metric],q.loc[tree,metric]
                        row[g+'_'+metric],row['tree_'+g+'_'+metric] = x,y
                        if metric=='wis':
                            row[g+'_pct'] = 100*(x/y-1)
                np.testing.assert_allclose(row['states_pct'],row['change_pct'])
                yield row


def plot(df):
    ink,better,worse = '#172f46','#006959','#a8461c'
    fig = plt.figure(figsize=(13,7.6))
    def line(y,text,size=10,**kw):
        fig.text(.04,y,text,color=ink,fontsize=size,**kw)
    line(.935,'How much accuracy do we give up to keep whole neural paths?',19,weight='bold')
    line(.885,'Fall 2026  /  State and DC scores relative to pooled quantile trees. Lower is better. Negative values favor the neural forecast.',11)
    a = fig.add_axes([.207,.36,.29,.42])
    b = fig.add_axes([.55,.36,.42,.42])
    a.set_xlim(-39,6)
    a.set_yticks(range(6),[f'{r.disease}   {r.signal}' for r in df.itertuples()])
    a.set_title('Weekly WIS across all horizons',fontsize=12,pad=14,color=ink,weight='bold')
    a.axvline(0,color=ink,linewidth=1)
    a.grid(axis='x',alpha=.15)
    a.set_xticks([-30,-20,-10,0],['−30%','−20%','−10%','0%'])
    a.tick_params(length=0,colors=ink,pad=8)
    keys = ['h0_pct','later_pct','peak_week_rps_pct','peak_wis_pct','reversal_brier_pct']
    b.set_xlim(-.5,len(keys)-.5)
    b.set_xticks(range(len(keys)),['Current\nWIS','Weeks 2–3\nWIS','Peak week\nRPS','Peak size\nWIS','Reversal\nBrier'])
    b.xaxis.tick_top()
    b.tick_params(length=0,colors=ink,pad=9)
    b.set_yticks([])
    for ax in (a,b):
        ax.set_ylim(5.5,-.5)
        ax.spines[:].set_visible(False)
        for j in (1.5,3.5):
            ax.axhline(j,color='#ccd7de',linewidth=1)
    for i,r in enumerate(df.itertuples()):
        a.plot([r.omit1_min,r.omit1_max],[i,i],color=better,lw=3,solid_capstyle='round')
        a.plot(r.change_pct,i,'o',color=better,ms=9,mec='white')
        a.text(r.omit1_min-.9,i,f'{r.change_pct:+.1f}%',ha='right',va='center',fontsize=9,color=ink)
        for j,k in enumerate(keys):
            x = getattr(r,k)
            color = np.array(to_rgb(better if x<0 else worse))
            b.add_patch(plt.Rectangle((j-.48,i-.46),.96,.92,color=1-(1-color)*min(abs(x)/45,.57),lw=0))
            b.text(j,i,f'{x:+.1f}%',color=ink,ha='center',va='center',weight='bold')
    line(.275,'Bars show the range after dropping each Wednesday in turn. Peak and reversal scores use complete four-week windows only.',10.5,weight='bold')
    line(.234,'Tree paths use the same neural draw IDs and weekly ranks, rescaled to tree quantiles. RPS scores the predicted week of the four-week maximum.')
    line(.192,'We selected these models retrospectively. Archived Wednesday reports run from Oct 14 (COVID from Nov 4) to Dec 9, with outcomes through Dec 12.')
    line(.15,'We trained on 2022–23 through 2025–26 using simulated preliminary reports and revised future labels. RSV admission labels start Nov 2, 2024.')
    line(.108,'Neural models also reconstructed four recent weeks. The flu MLP learned with ED delays, the local RSV GRU with gaps and the national COVID GRU')
    line(.076,'with smaller admission histories. Seven-leaf trees learned changes, with gaps for RSV and COVID and smaller COVID admission histories and labels.')
    line(.034,'Each neural model pooled eight fits at learning rate 0.0005. The CSV includes the second learning rate, raw scores, calibration and US results.',9)
    fig.savefig(OUT/'fall-tradeoff.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    df = pd.DataFrame(results())
    df.to_csv(OUT/'fall-tradeoff.csv',index=False)
    plot(df[df.rate=='base'])
    print(df.filter(regex='^(disease|signal|rate|.*_pct)$').round(2).to_string(index=False))

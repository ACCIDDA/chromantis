"""Partition neural minus tree WIS into tasks with and without current admission reports."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from direct import SPEC
from fall import OUT
from fall_inputs import SEASON


def costs(d):
    study,primary,_ = SPEC[d]
    tree = 'scaled_trees' if d=='covid' else 'tree'
    def read(name):
        return pd.read_csv(OUT/(name+'.csv'))
    def scenarios(tag):
        p = Path(__file__).parent/f'rp16-{d}-{tag}.json'
        return json.loads(p.read_text())['candidates']
    native = read(f'rp16-{d}-{study}-draws-weekly')
    earlier = read(f'{d}-shortlist-confirmation')
    fall = read(f'rp16-{d}-refit-weekly').assign(season=SEASON)
    for rate in ('base','slow'):
        model = primary.replace('base',rate)
        assert scenarios(study)[model]==scenarios('refit')[model]
        def pick(x,name,arm):
            take = x.model.eq(name)&x.group.isin(['states','admissions_gap','current_admissions'])
            return x[take].assign(source=arm)
        z = pd.concat([pick(native,model,'path'),pick(earlier,tree,'tree'),
                       pick(fall,'draws.'+model,'path'),pick(fall,tree,'tree')])
        for (s,v,t),g in z.groupby(['season','inputs','target']):
            assert g.groupby('group').n.nunique().eq(1).all()
            count = g[g.source=='path'].set_index('group').n
            assert count['states']==count['current_admissions']+count.get('admissions_gap',0)
            for metric in ['wis','logwis']:
                if g[metric].isna().all():
                    continue
                values = g.pivot(index='group',columns='source',values=metric)
                assert values.notna().all().all()
                scaled = values.mul(count,axis=0)
                np.testing.assert_allclose(scaled.loc['states'],scaled.drop('states').sum())
                diff = scaled.path-scaled.tree
                row = dict(disease=d,rate=rate,model=model,season=s,inputs=v,target=t,metric=metric)
                for group,key in [('states','all'),('current_admissions','current'),('admissions_gap','gap')]:
                    row[key+'_n'] = count.get(group,0)
                    row[key+'_contribution'] = 100*diff.get(group,0)/scaled.tree.states
                    if group in count:
                        row[key+'_pct'] = 100*diff[group]/scaled.tree[group]
                        row[key+'_path'] = values.path[group]
                        row[key+'_tree'] = values.tree[group]
                yield row


def plot(df):
    z = df[(df.rate=='base')&(df.inputs=='archived')&df.target.str.startswith('nhsn')&(df.metric=='wis')]
    assert len(z)==9
    ink,green,rust = '#19364b','#006a62','#ae4b20'
    fig = plt.figure(figsize=(12.4,8.1))
    def line(y,text,size=10,**kw):
        fig.text(.045,y,text,color=ink,fontsize=size,**kw)
    line(.938,'When admission reports were late, the model ranking changed',18,weight='bold')
    line(.885,'State and DC admission WIS relative to pooled trees. Negative values favor the neural paths. Each panel has its own scale.',11)
    labels = ['2024–25','2025–26','Fall 2026']
    ylabels = [f'{name}     {y}' for name in ['Flu','RSV','COVID'] for y in labels]
    for j,(column,title,start,end) in enumerate([('current','Current admissions',-38,15),
                                                  ('gap','Late or absent',-50,238),('all','All weeks',-43,120)]):
        a = fig.add_axes([.195+.26*j,.315,.238,.483])
        a.set_title(title,fontsize=12,weight='bold',color=ink,pad=12)
        a.set_ylim(8.5,-.5)
        a.set_xlim(start,end)
        a.set_yticks(range(9),ylabels if j==0 else ['']*9)
        a.set_xticks([])
        a.tick_params(length=0,colors=ink,pad=9)
        a.spines[:].set_visible(False)
        for y in [2.5,5.5]:
            a.axhline(y,color='#ccd9df',lw=1)
        a.axvline(0,color=ink,lw=.8)
        for i,x in enumerate(z[column+'_pct']):
            if not np.isfinite(x):
                a.text(7,i,'No gaps',va='center',color=ink,fontsize=10)
                continue
            color = green if x<0 else rust
            a.barh(i,x,color=color,height=.54)
            label = f'{x:+.1f}%' if abs(x)>=.05 else '≈ 0%'
            a.text(x+np.sign(x)*(end-start)*.025,i,label,va='center',
                   ha='right' if x<0 else 'left',color=ink,fontsize=10)
    line(.251,'In 2025–26, just 14% of COVID admission tasks had a gap. They account for 98% of the extra loss from using neural paths.',11,weight='bold')
    line(.204,'We left gaps unfilled at each Hub deadline. In fall 2026 only Nov 11 had missing admissions (RSV and COVID). Outcomes run through Dec 12.')
    line(.165,'Each full season was held out from 2022–23 through 2025–26. For fall 2026 we refit on all four seasons. RSV admissions start Nov 2, 2024.')
    line(.126,'All models learned from simulated preliminary histories and revised future labels. Neural models also reconstructed the four most recent weeks.')
    line(.087,'The flu MLP saw ED delays, the RSV neighbor GRU saw nationwide gaps and the national COVID GRU saw smaller admission histories.')
    line(.048,'Seven-leaf trees learned changes. RSV and COVID trees saw gaps. COVID trees also saw smaller counts and labels. All results are retrospective.')
    fig.savefig(OUT/'release-cost.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    data = pd.DataFrame(r for d in SPEC for r in costs(d))
    data.to_csv(OUT/'release-cost.csv',index=False)
    print(data[(data.inputs=='archived')&data.target.str.startswith('nhsn')&(data.metric=='wis')][
        ['disease','season','rate','all_n','gap_n','current_contribution','gap_contribution','all_pct']].round(2).to_string(index=False))
    plot(data)

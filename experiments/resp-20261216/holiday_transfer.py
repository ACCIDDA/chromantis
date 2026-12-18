"""Test a shared holiday adjustment against separate estimates from 2022 and 2023.

Use both early winters to estimate curvature in each series. RSV admissions
started mandatory reporting later, so never estimate their adjustment directly.
All choices follow inspection of the held-out winters. The grouped scores are
descriptive. Multiple leads for one Saturday do not give independent winters.
"""
from itertools import product

import numpy as np
import pandas as pd

from christmas import EARLY, PANEL, curvature, saturday
from fall import OUT, scores
from shortlist import BLEND, FRESH, PILOT, ROOT, candidates
from seasons import PROBLEM


def history():
    rows = []
    with np.load(PANEL) as panel:
        dates = panel['dates'].astype('datetime64[D]')
        assert panel['locations'][-1]=='US'
        for year in EARLY:
            days = saturday(year)+7*np.arange(-1,3)
            i = np.searchsorted(dates,days)
            np.testing.assert_array_equal(dates[i],days)
            for c,target in enumerate(panel['target_names']):
                if target=='nhsn_rsv_admissions':
                    continue
                kind,disease,_ = target.split('_')
                x = panel['targets'][i,:-1,c].astype(float)
                assert np.isfinite(x).all()
                z = np.log(x+(5. if kind=='nhsn' else .0005))
                for j,delta in enumerate(np.median(z[1:-1]-(z[:-2]+z[2:])/2,axis=1)):
                    rows.append(dict(kind=kind,disease=disease,year=year,week=j,delta=delta))
    h = pd.DataFrame(rows)
    h.to_csv(OUT/'holiday-transfer-training.csv',index=False)
    result = h.groupby(['kind','disease','week']).delta.mean().unstack()
    np.testing.assert_allclose(result.xs('flu',level='disease').values,curvature().T)
    return result


def factors(disease,h):
    for kind in ['nhsn','nssp']:
        z = h.loc[kind]
        shrunk = .5 if kind=='nhsn' else 1.
        for rule,delta in [('unchanged',np.zeros(2)),('pooled',z.mean().values),
                           ('other',z.drop(disease,errors='ignore').mean().values),
                           ('own',z.loc[disease].values if disease in z.index else None)]:
            if delta is not None:
                yield kind,rule,np.exp(shrunk*delta)


def evaluate():
    h = history()
    rows,paths = [],[]
    for disease,season in product(BLEND,PROBLEM.folds):
        study = PILOT[disease] if disease=='rsv' else FRESH[disease]
        f,models = candidates(disease,season,'archived',study)
        assert int(season[:4])>max(EARLY) and f['locations'][-1]=='US'
        week = (f['dates']-saturday(season[:4])).astype(int)//7
        i,j = np.nonzero((week==0)|(week==1))
        assert len(i)==8 and f['mask'][i,j].all()
        tree = 'scaled_trees' if disease=='covid' else 'tree'
        for name in (BLEND[disease],tree):
            for kind,rule,ratio in factors(disease,h):
                c = int(kind=='nssp')
                target = f['targets'][c]
                assert target.startswith(kind+'_'+disease+'_')
                mult = ratio[week[i,j]]
                q = models[name][:,i,j,c,:-1]*mult[:,None]
                y = f['truth'][i,j,c,:-1]
                if not c:
                    q = np.floor(q+.5)
                else:
                    q = q.clip(0,.25 if disease=='flu' else 1.)
                r = scores(q.reshape(len(q),-1).T,y.ravel(),c==0)
                rows.append(r.assign(target=target,season=season,model=name,rule=rule,
                                     ref=f['dates'][i,0].repeat(51),week=week[i,j].repeat(51),
                                     lead=j.repeat(51),factor=mult.repeat(51)))
        if disease=='flu':
            for rate in ('base','slow'):
                file = ROOT/study/'rises'/f'{season}-archived-{rate}'/'paths.csv.gz'
                d = pd.read_csv(file,parse_dates=['ref'])
                dates = f['dates'][np.unique(i),0]
                g = d[d.ref.isin(dates)&(d.location!='US')&d.model.isin(['ed_paths','christmas'])]
                assert len(g)==5*51*2*2
                assert not g.duplicated(['ref','location','target','model']).any()
                paths.append(g.assign(rate=rate,season=season))
    w = pd.concat(rows)
    by = w.groupby(['target','season','model','rule','ref','week','lead','factor'])
    assert by.size().eq(51).all()
    by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'holiday-transfer-weeks.csv')
    by = pd.concat(paths).groupby(['target','season','rate','model','ref'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'flu-holiday-confirm-paths.csv')
    tab = w.groupby(['target','season','model','rule']).wis.mean().unstack()
    print((100*(tab.div(tab.unchanged,axis=0)-1)).round(2).to_string())


def plot():
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT/'holiday-transfer-weeks.csv')
    d = d[d.model.isin(BLEND.values()) & d.rule.isin(['unchanged','pooled'])]
    assert d.groupby(['target','season','rule']).n.sum().eq(408).all()
    t = d.groupby(['target','season','rule']).wis.mean().unstack()
    order = [f'nhsn_{v}_admissions' for v in BLEND]+[f'nssp_{v}_proportion' for v in BLEND]
    fig,axes = plt.subplots(1,2,figsize=(12.8,8.3),sharey=True)
    fig.subplots_adjust(left=.166,right=.958,top=.774,bottom=.385,wspace=.16)
    fig.text(.044,.924,'A shared holiday adjustment helped admissions in both winters',fontsize=17,weight='bold')
    fig.text(.044,.87,'Change in weighted interval score for Christmas week and the following week. Lower is better. Each row covers 408 state and DC forecasts.',fontsize=10.5)
    y = np.array([6,5,4,2.6,1.6,.6])
    for season,ax in zip(PROBLEM.folds,axes,strict=True):
        s = t.xs(season,level='season').loc[order]
        v = 100*(s.pooled/s.unchanged-1)
        ax.set_title(season.replace('-','–'),fontsize=12,weight='bold',pad=14)
        ax.set_xlim(-29,38)
        ax.set_xticks([-20,-10,0,10,20,30],['−20%','−10%','0','+10%','+20%','+30%'])
        ax.set_yticks(y,['Flu admissions','RSV admissions','COVID admissions','Flu ED share','RSV ED share','COVID ED share'])
        ax.axvline(0,lw=1,color='#526069')
        ax.axhline(3.3,lw=1,color='#d9e2e6')
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e6edef')
        ax.tick_params(length=0,pad=8)
        ax.spines[:].set_visible(False)
        for j,value in zip(y,v,strict=True):
            color = '#05776a' if value<0 else '#ac4a21'
            ax.barh(j,value,height=.54,color=color)
            ax.text(value+np.sign(value),j,f'{value:+.1f}%',va='center',ha='right' if value<0 else 'left',
                    fontsize=10.5,color=color,weight='bold')
    fig.text(.044,.282,'The same fitted models saw archived Wednesday reports with gaps. Only the forecast levels changed.',fontsize=11,weight='bold')
    fig.text(.044,.246,
        'We multiplied admissions by 1.071 then 1.045 and ED shares by 1.137 then 1.048, based on local changes in log levels over Christmas in 2022 and 2023.\n'
        'We averaged across diseases, excluding RSV admissions before mandatory reporting began in November 2024. The two test winters informed this analysis.\n'
        'Each fold trained on the other three seasons of 2022–23 through 2025–26 with simulated preliminary reports and revised admissions and ED labels.\n'
        'Flu pairs B7 with a holiday network or, during gaps, trees with a network trained on delays. ED uses half trees, one quarter B7 and one quarter delay network.\n'
        'RSV pairs four neural models and a recurrent network with 25% trees for admissions. ED pairs the recurrent network and trees equally. RSV fits are preliminary.\n'
        'COVID pairs six neural models with 25% trees trained on original, half and quarter admissions histories and labels. ED tree weights vary by lead and reporting age.\n'
        'RSV and COVID use trees when admissions are missing. Each target week appears at four leads. Two shared holidays limit what we can infer for future winters.',
        va='top',fontsize=9.45,linespacing=1.46)
    fig.savefig(OUT/'holiday-transfer.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    evaluate()
    plot()

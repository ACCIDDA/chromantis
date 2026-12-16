"""Exploratory 50/50 quantile average after the Dec 12 admission release. No retraining."""
import argparse
import numpy as np
import pandas as pd
from score import ROOT, KEYS, LEVELS, metrics

def pair(ref, day, root=ROOT):
    def load(key):
        path = root/key/day/f'{ref}-ACCIDDA-Chromantis.csv'
        d = pd.read_csv(path, dtype={'location':str})
        assert d.output_type.eq('quantile').all()
        return d.set_index([*KEYS,'horizon','output_type','output_type_id']).sort_index()
    a,b = load('holidays'),load('b7')
    assert a.index.is_unique and a.index.equals(b.index)
    mix = (a+b)/2
    mask = mix.index.get_level_values('target').str.endswith('hosp')
    mix.loc[mask,'value'] = np.floor(mix.loc[mask,'value']+.5)
    out = mix.reset_index()[['reference_date','target','horizon','target_end_date','location','output_type','output_type_id','value']]
    q = out.pivot(index=KEYS, columns='output_type_id',values='value')[LEVELS].to_numpy()
    assert np.isfinite(q).all() and (q>=0).all() and (np.diff(q,axis=1)>=0).all()
    return out

def score():
    root = ROOT/'scores'
    d = pd.read_csv(root/'flusight-tasks.csv',dtype={'location':str})
    obs = d[d.model=='b7'][KEYS[1:]+['observation']].drop_duplicates()
    frames = [pair(str((day+pd.Timedelta(days=3)).date()),str(day.date()))
              for day in pd.date_range('2026-10-14','2026-12-09',freq='7D')]
    q = pd.concat(frames).pivot(index=KEYS,columns='output_type_id',values='value')
    mix = metrics(q,obs,'equal')
    mix['area'] = np.where(mix.location=='US','US','states')
    assert len(mix)==len(d[d.model=='b7'])
    rows = []
    for (area,target),g in pd.concat([d,mix]).groupby(['area','target']):
        for metric in ['wis','logwis']:
            w = g.pivot(index=KEYS,columns='model',values=metric).dropna()
            by = w.groupby(level='reference_date').sum()
            loo = by.sum()-by
            for name in w.columns:
                rows.append(dict(area=area,target=target,metric=metric,model=name,n=len(w),score=w[name].mean(),
                    equal_change_pct=100*(w.equal.sum()/w[name].sum()-1),
                    equal_worst_loo_pct=100*((loo.equal/loo[name]).max()-1),
                    equal_wins=(by.equal<by[name]).sum(),latest_target=w.groupby(level='target_end_date')[name].mean().iloc[-1]))
    table = pd.DataFrame(rows)
    table.to_csv(root/'flu-pair.csv',index=False)
    print(table[(table.metric=='wis') & (table.area=='states')].round(5).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--today',action='store_true')
    p.add_argument('--early',action='store_true',help='Use the Dec 16 flu-only snapshot')
    args = p.parse_args()
    if args.today:
        root = ROOT/'early' if args.early else ROOT
        folder = root/'equal/2026-12-16'
        folder.mkdir(parents=True,exist_ok=True)
        pair('2026-12-19','2026-12-16',root).to_csv(folder/'2026-12-19-ACCIDDA-Chromantis.csv',index=False)
    else:
        score()

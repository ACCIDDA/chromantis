"""Recombine eight fits per recipe, each trained with the scored season excluded."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from chromantis.evaluation.ensembles import combine
from score import ROOT, LEVELS

O=ROOT/'heldout'
HERE=Path('data/experiments')
OTHER=Path('../nowcast-20261113/data/experiments')
RUNS={'covid':OTHER/'cv-s-r01','rsv':HERE/'rsv-tree-20261013-r03-leaders',
      'flusight':OTHER/'flu-s-cal0-main','holidays':HERE/'rp11-increments-repeat',
      'shifted':HERE/'rp11-increments-repeat','national':HERE/'rp11-joint-design-confirm',
      'neighbors':HERE/'rp11-joint-design-confirm','b7':OTHER/'flu-mix-b7m'}
seasons=['2024-2025','2025-2026']

def folders(k):
    root=RUNS[k]
    release=json.loads((ROOT/k/'release.json').read_text())
    view={.5:'half',1.:'corrected'}[release.get('correction_strength',1.)]
    if k=='b7':
        g=json.loads((root/'groups.json').read_text())
        groups={name:[OTHER.parent.parent/p for p in g['recipes'][name]['runs'][:8]]
                for name in g['groups']['B7 [16 seeds]']}
    else:
        by={json.loads((Path(entries[0]['checkpoint'])/'manifest.json').read_text())['scenario']:name
            for name,entries in release['recipes'].items()}
        groups={n:[] for n in by.values()}
        for r in sorted(csv.DictReader((root/'runs.csv').open()),key=lambda r:int(r['seed'])):
            if r['scenario'] not in by or r['status']!='complete':continue
            dest=groups[by[r['scenario']]]
            if len(dest)<8:dest.append((root/'replay-reported' if k=='rsv' else root)/r['attempt'])
    assert len(groups)==len(release['recipes']) and all(len(v)==8 for v in groups.values()),groups
    for group,paths in groups.items():
        for r in set(p.parents[2] for p in paths):
            if k=='rsv':r=root
            problem=json.loads((r/'problem.json').read_text())
            assert set(seasons)<=set(problem['folds']['ids']) and problem['folds']['kind']=='leave_one_season_out'
            assert set(problem['folds']['training_ids'])=={'2022-2023','2023-2024',*seasons}
            assert problem['evaluation']['inputs']=='reported' or k=='rsv'
    return [p for group in groups.values() for p in group],view

def score(k,paths,view):
    out=[]
    for delta,season in zip([2,1],seasons):
        days=pd.date_range('2026-10-14',periods=9,freq='7D')-pd.Timedelta(weeks=52*delta)
        refs=(days+pd.Timedelta(days=3)).strftime('%Y-%m-%d')
        def one(p):
            f=p/('eval_'+season)/view/'forecasts.npz'
            with np.load(f,allow_pickle=False) as a:
                dates=a['target_dates'].astype(str)
                ix=[list(dates[:,0]).index(d) for d in refs]
                names=list(a['target_names'].astype(str))
                disease={'national':'covid','neighbors':'rsv','rsv':'rsv','covid':'covid'}.get(k,'flu')
                cs=[names.index('nhsn_'+disease+'_admissions'),names.index('nssp_'+disease+'_proportion')]
                assert np.allclose(a['quantile_levels'],LEVELS)
                return (np.take(a['quantiles'][:,ix],cs,axis=3),np.take(a['truth'][ix],cs,axis=2),
                        np.take(a['mask'][ix],cs,axis=2),dates[ix],a['locations'].astype(str))
        with ThreadPoolExecutor(6) as pool: parts=list(pool.map(one,paths))
        for part in parts[1:]:
            for a,b in zip(part[1:],parts[0][1:]):np.testing.assert_array_equal(a,b)
        values=np.stack([part[0] for part in parts])
        assert values.shape==(len(paths),23,9,4,2,52)
        q=np.stack([combine([dict(channels=[0,1],values=values)],j,'mixture') for j in range(2)],axis=3)
        q[:,:,:,0]=np.floor(q[:,:,:,0]+.5)
        if k in ['flusight','b7','holidays','shifted']:q[:,:,:,1]=np.minimum(.25,q[:,:,:,1])
        out.append((q,*parts[0][1:],days.strftime('%Y-%m-%d').to_numpy(dtype=str)))
    q,y,m,t,loc,d=zip(*out)
    assert np.array_equal(*loc)
    np.savez_compressed(O/(k+'.npz'),q=np.concatenate(q,axis=1),truth=np.concatenate(y),mask=np.concatenate(m),
                        dates=np.concatenate(t),locs=loc[0],days=np.concatenate(d),sources=np.array(list(map(str,paths))))
    print(k,'complete',len(paths),view,flush=True)

if __name__=='__main__':
    O.mkdir(exist_ok=True)
    for k in RUNS:
        f=O/(k+'.npz')
        if sys.argv[1]=='status':
            print(k,'complete' if f.exists() else 'pending')
            continue
        if sys.argv[1]=='rank' and f.exists():continue
        paths,view=folders(k)
        print(k,len(paths),view,flush=True)
        if sys.argv[1]=='rank':score(k,paths,view)

"""Does pretraining help the B7 blend after routing missing reports to the same trees?"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blend_paths import margins
from coupling import CASES,tree_quantiles
from fall import OUT
from issue_uncertainty import compare
from refit import weekly
from strict import DEST


def matched_losses(data,metric):
    assert data.groupby('ref').n.nunique().eq(1).all()
    assert data.groupby(['arm','ref']).size().groupby('arm').nunique().eq(1).all()
    return data.groupby(['arm','ref'])[['n',metric]].mean().reset_index().rename(columns={'arm':'model'})


def confirmation(root,names):
    # Average within decoder and training-delay policy before pairing on issue dates.
    # The original four-way comparison used this same raw state/DC support.
    frames,rows = [],[]
    for name in names:
        rate,decoder,delay,arm = name.split('.')
        d = pd.read_csv(root/name/'issues.csv').query("kind=='mixture'").copy()
        frames.append(d.assign(family=decoder+'.'+delay,arm=arm,rate=rate,wis=d.wis_sum/d.n,logwis=d.logwis_sum/d.n))
    data = pd.concat(frames,ignore_index=True)
    for (season,view,target),group in data.groupby(['season','inputs','target']):
        for metric in ('wis','logwis'):
            if group[metric].isna().all():
                continue
            assert group.groupby(['ref','family','arm']).rate.nunique().eq(2).all()
            pairs = [('varied_pair','none'),('varied_pair','modern_pair'),('modern_pair','none')]
            for family,d in group.groupby('family'):
                rows.extend(compare(matched_losses(d,metric),pairs,metric,season=season,inputs=view,
                                    target=target,family=family))
    pd.DataFrame(rows).to_csv(OUT/f'{root.parent.name}-native-uncertainty.csv',index=False)


def analyze(study):
    root = Path('data/experiments')/study/'paired'
    names = json.loads((Path(__file__).parent/f'{study}.json').read_text())['candidates']
    if study=='rp16-flu-wave-confirm':
        confirmation(root,names)
    rows,changes = [],[]
    for season,view in CASES:
        with np.load(DEST/view/f'flu-{season}.npz') as f:
            fixed = dict(f)
        ref = margins(fixed,tree_quantiles(season,view))
        fresh = (fixed['age']==0).all(1)[None,:,None,None,:]
        issues = []
        for name in ['fixed',*names]:
            if name=='fixed':
                q = ref['half_gaps']
                family,arm = 'fixed','fixed'
            else:
                with np.load(root/name/f'flu-{season}-{view}.npz') as f:
                    for k in ['dates','targets','locations']:
                        np.testing.assert_array_equal(f[k],fixed[k])
                    half = (fixed['b7']+f['q'])/2
                half[:,:,:,0] = np.floor(half[:,:,:,0]+.5)
                q = np.where(fresh,half,ref['tree'])
                family = '.'.join(name.split('.')[1:3]) if study=='rp16-flu-wave-confirm' else 'shared'
                arm = name.split('.')[-1]
            r,w = weekly(q,fixed,dict(model=name,arm=arm,family=family,season=season,inputs=view))
            rows.extend(r)
            issues.extend(w)
        data = pd.concat(issues,ignore_index=True)
        # Equal weight per learning rate and pretraining duration. Average losses across settings.
        for (family,target),g in data[data.family!='fixed'].groupby(['family','target']):
            d = pd.concat([g,data[(data.family=='fixed') & (data.target==target)]])
            pairs = [(k,b) for k in g.arm.unique() for b in ['none','modern_pair','fixed'] if k!=b]
            for metric in ['wis','logwis']:
                if d[metric].notna().all():
                    changes.extend(compare(matched_losses(d,metric),pairs,metric,season=season,inputs=view,
                                           target=target,family=family))
    summary = pd.DataFrame(rows)
    base = pd.read_csv(OUT/'rp16-blend-weekly.csv')
    keys = ['season','inputs','target','group']
    baseline = base[(base.season.isin(summary.season))&(base.model=='half_gaps')].set_index(keys)
    ours = summary[summary.model=='fixed'].set_index(keys)
    assert len(baseline)==len(ours)
    np.testing.assert_allclose(ours[['wis','logwis','n']],baseline.loc[ours.index,['wis','logwis','n']],equal_nan=True)
    summary.to_csv(OUT/f'{study}-tree-blend.csv',index=False)
    contrasts = pd.DataFrame(changes)
    contrasts.to_csv(OUT/f'{study}-tree-blend-uncertainty.csv',index=False)
    return contrasts


if __name__=='__main__':
    result = analyze(sys.argv[1])
    print(result.query("inputs=='archived' and metric=='wis' and model=='varied_pair'")[
        ['family','target','season','baseline','score','reference_score','change_pct','omit4_min','omit4_max']
    ].round(4).to_string(index=False))

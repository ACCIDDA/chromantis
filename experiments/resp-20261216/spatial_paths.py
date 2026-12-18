"""Do the complete draws capture how many states rise together and their combined burden?"""
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.extract import HHS_REGIONS
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, OUT, scores
from issue_uncertainty import compare
from rises import CASES, DISEASE, EXTRA, METHODS, NOISE, STUDY, STRICT, common, couple, templates
from trajectory import draw_bank, files, metrics

ROOT = STUDY/'spatial-paths'


def assignments(locations,n,seed):
    # No state or DC is split across draws, weeks or channels. The permutations
    # are diagnostic only. The direct US series has a different geographic scope.
    assert locations[-1]=='US' and len(locations)==52
    regions = {s:r for r,states in HHS_REGIONS.items() for s in states.split()}
    region = np.array([regions[s] for s in locations[:-1]])
    assert len(np.unique(region))==10
    rng = np.random.default_rng(seed)
    by_region = np.stack([rng.permutation(n) for _ in range(10)],axis=1)[:,region-1]
    by_state = np.stack([rng.permutation(n) for _ in region],axis=1)
    return dict(intact=None,regional=by_region,independent=by_state)


def events(x):
    # Last two weeks vs first two, by target. Count states and DC, never sum ED shares.
    early = x[...,:2,:,:].mean(-3)
    late = x[...,2:,:,:].mean(-3)
    up = late-early >= np.maximum(.10*early,np.array([5.,.0005])[:,None])
    return dict(admissions_rising=up[...,0,:].sum(-1),ed_rising=up[...,1,:].sum(-1),
                both_rising=up.all(-2).sum(-1),four_week_admissions=x[...,0,:].sum((-2,-1)))


def score(x,y,ok):
    results = []
    predicted,observed = events(x),events(y)
    for label,v in predicted.items():
        if not (ok.all() if label=='both_rising' else ok[int(label=='ed_rising')]):
            continue
        truth = observed[label]
        q = np.quantile(v,LEVELS)
        row = scores(q[None],np.array([truth]),True).iloc[0].to_dict()
        row.update(outcome=label,actual=truth,lo=q[2],median=q[len(q)//2],hi=q[-3])
        if label.endswith('rising'):
            row.update(majority_brier=((v>=26).mean()-(truth>=26))**2)
        else:
            # A single forecast of the sum over 51 jurisdictions, compared with the same sum.
            pm = metrics(x[:,:,0].sum(-1)[None],y[:,0].sum(-1)[None],True).iloc[0]
            np.testing.assert_allclose(row['wis'],pm.total_wis)
            row.update(peak_week_rps=pm.peak_week_rps,peak_wis=pm.peak_wis,reversal_brier=pm.reversal_brier)
        results.append(row)
    return results


def collect(season,view,rate):
    root = STRICT/'rv-s-r01' if DISEASE=='rsv' else STRICT
    with np.load(root/view/f'{DISEASE}-{season}.npz') as f:
        fixed = dict(f)
    q = common(fixed,season,view)
    jobs = {j['name']:j for j in read_jobs(STUDY)}
    names = templates(rate)
    assert all(jobs[names[0]]['seeds']==jobs[k]['seeds'] for k in names)
    banks = [draw_bank(files(jobs[k],season,view,STUDY),fixed,view,continuous=True) for k in names]
    rows = []
    for i,ref in enumerate(fixed['dates'][:,0]):
        ok = fixed['mask'][i,:,:,:-1].all((0,2))
        if not ok.any():
            continue
        y = fixed['truth'][i,:,:,:-1]
        for name,x in couple([b[i] for b in banks],q[:,i],ref).items():
            local = x[...,:-1]
            orders = assignments(fixed['locations'],len(x),9216+i)
            for linkage,idx in orders.items():
                z = local if idx is None else np.take_along_axis(local,idx[:,None,None,:],axis=0)
                if idx is not None:
                    np.testing.assert_array_equal(z[:,:,0].sum(0),local[:,:,0].sum(0))
                for row in score(z,y,ok):
                    rows.append(dict(ref=ref,template=name,linkage=linkage,**row))
    ROOT.mkdir(exist_ok=True)
    path = ROOT/f'{season}-{view}-{rate}.csv'
    pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False)
    path.with_suffix('.tmp').replace(path)


def rank():
    rows,tests = [],[]
    for season,view,rate in CASES:
        data = pd.read_csv(ROOT/f'{season}-{view}-{rate}.csv')
        data['model'] = data.template+'.'+data.linkage
        for outcome,g in data.groupby('outcome'):
            info = dict(season=season,inputs=view,rate=rate,outcome=outcome)
            assert g.groupby('ref').actual.nunique().eq(1).all()
            assert g.groupby('ref').size().eq(3*len(METHODS)).all()
            by = g.groupby(['template','linkage'])
            rows.append(by.mean(numeric_only=True).assign(n=by.size(),**info).reset_index())
            pairs = [(m+'.intact',m+'.'+k) for m in g.template.unique() for k in ['regional','independent']]
            pairs.extend((m+'.intact',k+'.intact') for m,k in [('changes','usual'),('trend','changes'),('equal_paths','usual')])
            pairs.extend((m+'.intact',k+'.intact') for m in NOISE for k in ['usual','changes'])
            pairs.extend((m+'.intact',k+'.intact') for m in EXTRA for k in ['usual','changes','random_trend'])
            # If a state is missing, preserve the calendar and give the issue zero weight.
            dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D').strftime('%Y-%m-%d')
            idx = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
            d = g.assign(n=1).set_index(['ref','model']).reindex(idx,fill_value=0).reset_index()
            for metric in ('wis','logwis','majority_brier','peak_week_rps','peak_wis','reversal_brier'):
                if g[metric].notna().all() and (g.groupby('model')[metric].sum()>0).all():
                    for r in compare(d,pairs,metric,**info):
                        tests.append(dict(r,issues=g.ref.nunique()))
    result = pd.concat(rows)
    result.to_csv(OUT/f'{STUDY.name}-spatial.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'{STUDY.name}-spatial-uncertainty.csv',index=False)
    print(result.query("inputs=='archived' and rate=='base' and template=='changes'").pivot(
        index=['outcome','season','n'],columns='linkage',values=['wis','c90']).round(3).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        names = {j['name'] for j in read_jobs(STUDY)}
        assert all(set(templates(r))<=names for _,_,r in CASES)
        todo = [i for i,(s,v,r) in enumerate(CASES) if not (ROOT/f'{s}-{v}-{r}.csv').is_file()]
        print(len(CASES),'spatial comparisons,',len(todo),'remaining')
        print(','.join(map(str,todo)))

"""Use the ranks of intact four-week trajectories without changing any weekly sample distribution."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

from chromantis.experiment.planner import read_jobs
from coupling import CASES, TREES, alternatives, tree_quantiles
from fall import OUT
from issue_uncertainty import compare
from trajectory import draw_bank, files, metrics

ROOT = Path('data/experiments/rp16-path-ranks')
STUDY = ROOT.with_name('rp16-flu-changes')
TEMPLATES = ['existing', 'base.shared.change0', 'base.shared.change2',
             'base.weekly.change0', 'base.weekly.change2', 'slow.weekly.change0.5']
PAIRS = [(m,'existing') for m in TEMPLATES[1:]]
OUT_NAME = 'flu-path-ranks'
if os.environ.get('CONFIRM')=='1':
    ROOT = ROOT.with_name('rp16-path-ranks-confirm')
    STUDY = STUDY.with_name('rp16-flu-confirm')
    OUT_NAME += '-confirm'
    TEMPLATES,PAIRS = [],[]
    for rate in ['base','slow']:
        shared,change,noise,both = [rate+'.'+suffix for suffix in
            ['shared.change0','shared.change2','weekly.change0','weekly.change2']]
        TEMPLATES.extend([shared,change,noise,both])
        PAIRS.extend([(both,shared),(change,shared),(noise,shared),(both,change),(both,noise)])
MARGINS = ['neural','tree','gaps']
JOBS = [(s,v,t) for s,v in CASES for t in TEMPLATES]
SCORES = ['peak_week_rps','peak_wis','peak_logwis','total_wis','total_logwis',
          'interior_brier','interior_prob','interior_actual','later_brier']


def couple(x,order):
    # Scatter rank-sorted values into the original template member slots in every cell.
    y = np.empty_like(x)
    values = np.sort(x,axis=0)
    np.put_along_axis(y,order,values,axis=0)
    np.testing.assert_array_equal(np.sort(y,axis=0),values)
    return y


def collect(season,view,name):
    ROOT.mkdir(parents=True,exist_ok=True)
    with np.load(TREES/f'{season}-test.npz') as f:
        fixed = {k:f[k] for k in ('age','locations','targets','truth','mask','dates')}
    q = tree_quantiles(season,view)
    x = draw_bank(files(None,season,view),fixed,view,continuous=True)
    if name!='existing':
        job = next(j for j in read_jobs(STUDY) if j['name']==name)
        z = draw_bank(files(job,season,view,STUDY),fixed,view,continuous=True)
        assert z.shape==x.shape
    keep = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
    locs = fixed['locations']
    rows,examples = [],{m:[] for m in MARGINS}
    for i,day in enumerate(fixed['dates'][:,0]):
        fresh = (fixed['age'][i]==0).all(0)
        # Use continuous draws for the template to avoid arbitrary ranks on rounded counts.
        if name!='existing':
            order = np.argsort(z[i],axis=0,kind='stable')
        for marginal,v in alternatives(x[i],q[i],fresh):
            if marginal not in MARGINS:
                continue
            y = v if name=='existing' else couple(v,order)
            examples[marginal].append(y[keep].copy())
            for c,target in enumerate(fixed['targets']):
                take = fixed['mask'][i,:,c].all(0)
                if not take.any():
                    continue
                obs = fixed['truth'][i,:,c].T[take]
                r = metrics(y[:,:,c].transpose(2,0,1)[take],obs,c==0)
                rows.append(r.assign(ref=day,location=locs[take],target=target,marginal=marginal,
                                     fresh=fresh[take],high=obs.mean(1)>=(100 if c==0 else .01)))
    base = ROOT/f'{season}-{view}-{name}'
    np.savez_compressed(str(base)+'-sample.npz',**{k:np.stack(v) for k,v in examples.items()},
                        **fixed,member=keep)
    pd.concat(rows).to_csv(str(base)+'.tmp.gz',index=False)
    Path(str(base)+'.tmp.gz').replace(str(base)+'.csv.gz')
    print(season,view,name,len(x),'issues',flush=True)


def rank():
    summary,uncertainty = [],[]
    metrics_to_compare = ['peak_week_rps','peak_wis','interior_brier','later_brier','total_wis']
    columns = SCORES
    if 'existing' not in TEMPLATES:
        columns = SCORES+['reversal_brier','reversal_prob','reversal_actual']
        metrics_to_compare.append('reversal_brier')
    if 'existing' in TEMPLATES:
        prior = pd.read_csv(OUT/'flu-coupled-paths.csv').query("group=='all'")
    for season,view in CASES:
        d = pd.concat([pd.read_csv(ROOT/f'{season}-{view}-{t}.csv.gz').assign(model=t) for t in TEMPLATES])
        keys = ['target','marginal','ref','location']
        assert not d.duplicated(keys+['model']).any() and d.groupby(keys).size().eq(len(TEMPLATES)).all()
        for (target,marginal),g in d.groupby(keys[:2]):
            meta = dict(season=season,inputs=view,target=target,marginal=marginal)
            states = g[g.location!='US']
            if 'existing' in TEMPLATES:
                select = dict(season=season,inputs=view,target=target,model=marginal)
                old = prior[np.logical_and.reduce([prior[k]==v for k,v in select.items()])].iloc[0]
                unchanged = states[states.model=='existing']
                assert len(unchanged)==old.n
                np.testing.assert_allclose(unchanged[SCORES].mean().to_numpy(),old[SCORES].to_numpy(float),atol=1e-6)
            for group,b in [('states',states),('US',g[g.location=='US']),('high',states[states.high]),
                            ('both_fresh',states[states.fresh]),('gap',states[~states.fresh])]:
                if b.empty:
                    continue
                by = b.groupby('model')
                summary.append(by[columns].mean().assign(**meta,group=group,n=by.size()).reset_index())
            by = states.groupby(['ref','model'])
            issues = by[columns].mean().assign(n=by.size()).reset_index()
            for metric in metrics_to_compare:
                if issues[metric].notna().all():
                    uncertainty.extend(compare(issues,PAIRS,metric,**meta))
    results = pd.concat(summary)
    results.to_csv(OUT/f'{OUT_NAME}.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/f'{OUT_NAME}-uncertainty.csv',index=False)
    print(results.query("group=='states' and marginal=='gaps' and inputs=='archived'")[
        ['target','season','model','peak_week_rps','peak_wis','interior_brier']].round(4).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*JOBS[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,(s,v,t) in enumerate(JOBS) if not (ROOT/f'{s}-{v}-{t}.csv.gz').exists()]
        print(len(JOBS),'combinations,',len(todo),'remaining')
        print(','.join(map(str,todo)))

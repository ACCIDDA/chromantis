"""Fit a bias-only final layer to archived forecasts without changing the underlying networks."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.experiment.provenance import sha256
from fall import OUT, scale, scores
from issue_uncertainty import compare
from paths import DATA
from seasons import PAIRS
from strict import reference, CASES
from weekly import adaptive, update

DEST = Path('data/experiments/rp16-bias')
GRID = np.arange(-10,11)/50
# At a shift of 0.1 in log count or log odds, charge a tenth of one issue's WIS.
PENALTY = 10*GRID**2


def shift(x,b,count,cap):
    """Same monotone output layer for every percentile or member. Never shuffle weeks."""
    if b==0:
        return x
    mult = np.exp(b)
    if count:
        return np.floor((x+.5)*mult).clip(min=0)
    return (mult*x/(1+(mult-1)*x)).clip(0,cap)


def run(disease,season):
    spec = json.loads(Path('data/experiments/rp16-joint/experiment.json').read_text())
    assert sha256(DATA)==spec['dataset_sha256']
    panel = for_hub(load(DATA),'flusight' if disease=='flu' else disease)
    state = panel['locations']!='US'
    pa,ch = PAIRS[disease][:2]
    rows,issues,trace = [],[],[]
    with np.load(reference(disease,season)) as f:
        np.testing.assert_array_equal(f['locations'],panel['locations'])
        dates = f['dates']
        np.testing.assert_array_equal(dates,dates[:,:1]+7*np.arange(4))
        assert (np.diff(dates[:,0]).astype(int)==7).all()
        for c,signal in enumerate(f['targets']):
            count = c==0
            a,b = [f[k][:,:,:,c,:][:,:,:,state].transpose(1,2,3,0) for k in (pa,ch)]
            info = dict(season=season,target=signal)
            pred = dict(half=scale(.5*a+.5*b,1.,count),challenger=b)
            pred['weights'],_ = adaptive(a,b,dates,panel,signal,state,.5)
            for name in ['half','challenger']:
                choices = np.stack([shift(pred[name],v,count,.25 if disease=='flu' else 1.) for v in GRID])
                for lag in [0,1]:
                    key = f'{name}-bias{lag}'
                    pred[key],log = update(choices,dates,panel,signal,state,GRID,PENALTY,delay=lag,window=8)
                    for r in log:
                        off = r.pop('weight')
                        assert r['weeks'] or off==0
                        trace.append(dict(**info,model=key,offset=off,**r))

            # Revised targets, retrospective peaks and reporting groups enter only in scoring.
            valid = f['mask'][:,:,c,:][:,:,state]
            obs = f['truth'][:,:,c,:][:,:,state]
            i,h,l = np.nonzero(valid)
            peak = dates.ravel()[np.where(valid,obs,-np.inf).reshape(-1,state.sum()).argmax(0)]
            near = abs((dates[i,h]-peak[l]).astype(int))<=14
            age = f['age'][:,c,state][i,l]
            groups = dict(all=h>=0,fresh=age==0,stale=age>0,absent=age<0,later=h>=2,
                          peak=near,summer=np.isin(pd.DatetimeIndex(dates[i,h]).month,[6,7,8]))
            groups.update({f'h{j}':h==j for j in range(4)})
            for name,q in pred.items():
                stat = scores(q[valid],obs[valid],count)
                for group,take in groups.items():
                    if take.any():
                        rows.append(dict(**info,model=name,group=group,n=take.sum(),**stat[take].mean().to_dict()))
                by = stat.assign(ref=dates[i,0]).groupby('ref')
                issues.append(by[['wis','logwis']].mean().assign(**info,model=name,n=by.size()).reset_index())
    DEST.mkdir(parents=True,exist_ok=True)
    for key,frame in [('offsets',pd.DataFrame(trace)),('issues',pd.concat(issues)),('scores',pd.DataFrame(rows))]:
        frame.to_csv(DEST/f'{disease}-{season}-{key}.csv',index=False)


def rank():
    def combine(key):
        df = pd.concat(pd.read_csv(DEST/f'{d}-{s}-{key}.csv') for d,s in CASES)
        df.to_csv(OUT/f'bias-{key}.csv',index=False)
        return df
    results = combine('scores')
    combine('offsets')
    issues = combine('issues')
    # Require identical state/DC task counts and scores to the earlier weekly replay.
    old = pd.read_csv(OUT/'weekly-issues.csv').rename(columns={'reference':'ref'})
    check = issues[issues.model.isin(['weights','half'])].replace({'model':{'weights':'weekly-neural'}})
    joined = check.merge(old,on=['target','season','model','ref'],validate='1:1')
    assert len(joined)==len(check)
    np.testing.assert_allclose(joined[['n_x','wis_x']],joined[['n_y','wis_y']])
    from hub_weeks import summarize
    summarize(issues.assign(inputs='archived')).to_csv(OUT/'hub-weeks-bias.csv',index=False)
    tests = [(f'{m}-bias{k}',m) for m in ['half','challenger'] for k in (0,1)]
    tests += [('half-bias0','weights'),('half-bias1','weights')]
    rows = []
    for (target,season),g in issues.groupby(['target','season']):
        for metric in ['wis','logwis']:
            if g[metric].notna().all():
                rows.extend(compare(g,tests,metric,target=target,season=season))
    pd.DataFrame(rows).to_csv(OUT/'bias-uncertainty.csv',index=False)
    print(results.query("group=='all'").pivot(index=['target','season'],columns='model',values='wis').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        run(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = []
        for i,(d,s) in enumerate(CASES):
            source = reference(d,s)
            assert source.is_file()
            scores_file = DEST/f'{d}-{s}-scores.csv'
            if not scores_file.is_file() or (d=='rsv' and source.stat().st_mtime>scores_file.stat().st_mtime):
                todo.append(i)
        print(len(CASES),'replays,',len(todo),'remaining')
        print(','.join(map(str,todo)))

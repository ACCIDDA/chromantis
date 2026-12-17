"""Forward replay with weights fitted only on earlier predictions and labels visible that Wednesday."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.provenance import sha256
from fall import LEVELS, OUT, WEIGHTS, loss, scale, scores
from paths import DATA, candidates, features, library, nearest
from seasons import PAIRS, POP, PROBLEM
from strict import reference, CASES

DEST = Path('data/experiments/rp16-weekly')


def adaptive(a,b,dates,panel,signal,state,prior):
    """Fit a single weight across states for each horizon, re-scoring the last eight released weeks."""
    count = signal.endswith('admissions')
    choices = np.stack([scale((1-w)*a+w*b,1.,count) for w in WEIGHTS])
    # Changing the weight by .25 costs .125 of one issue's average WIS.
    return update(choices,dates,panel,signal,state,WEIGHTS,2*(np.array(WEIGHTS)-prior)**2)


def update(choices,dates,panel,signal,state,grid,penalty,*,delay=0,window=None):
    """Fit each lead separately, using only the target vintages released by this issue."""
    forecast = np.empty_like(choices[0])
    trace = []
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    c = list(panel['target_names']).index(signal)
    ref = dates[:,0]
    for t,day in enumerate(ref):
        now = day-3
        w = np.searchsorted(issued,now)
        assert issued[w]==now
        labels = panel['asof_targets'][w][:,state,c]
        assert not np.isfinite(labels[days>now-4]).any()
        for h in range(4):
            end = now-4-7*delay
            eligible = np.flatnonzero(dates[:t,h] <= end)
            if window is not None:
                eligible = eligible[dates[eligible,h]>end-7*window]
            history, used = [], []
            for j in eligible[::-1]:
                label_day = dates[j,h]
                assert ref[j]+7*h==label_day and label_day<=end
                r = np.searchsorted(days,label_day)
                assert days[r]==label_day
                good = np.isfinite(labels[r])
                if good.sum()<26:
                    continue
                y = labels[r,good]
                risk = np.array([loss(q[j,h,good],y).mean() for q in choices])
                history.append(risk/max(risk.mean(),1.e-10))
                used.append(label_day)
                if len(used)==8:
                    break
            objective = penalty.copy()
            if history:
                objective += np.sum(history,axis=0)
            pick = int(objective.argmin())
            forecast[t,h] = choices[pick,t,h]
            trace.append(dict(issue=now,h=h,weight=grid[pick],weeks=len(used),
                              last_label=used[0] if used else None,cutoff=panel['forecast_cutoff_utc'][w]))
    return forecast, trace


def history_paths(panel,signal,season,ref,state,base):
    """Use 128 timing-matched paths when a complete prefix is visible. Otherwise retain base."""
    locs = panel['locations'][state]
    count = signal.endswith('admissions')
    unit = POP.loc[locs].to_numpy()/500000 if count else np.full(len(locs),.001)
    nbr = nearest(locs)
    x,y,_ = library(panel,signal,state,nbr,unit,season)
    c = PROBLEM.targets.index(signal)
    hist = np.full((len(ref),6,len(locs)),np.nan)
    eps = episodes(panel,PROBLEM,PROBLEM.targets,6,'archived',require_labels=False)
    for e in eps:
        day = np.datetime64(e['target_dates'][0])
        if day not in ref:
            continue
        i = np.searchsorted(ref,day)
        assert np.datetime64(e['context_dates'][-1])+7==day and not e['filled'].any()
        hist[i] = np.where(e['available'][:,c][:,state],e['values'][:,c][:,state],np.nan)
    z = features(np.log1p(hist/unit),ref,nbr)
    usable = np.isfinite(z).all(2)
    i,l = np.nonzero(usable)
    q = candidates(x,y,z[i,l])[128,True]
    pred = base.copy()
    pred[i,:,l] = scale(np.expm1(q.clip(min=0))*unit[l,None,None],1.,count)
    return pred,usable


def run(disease,season):
    spec = json.loads(Path('data/experiments/rp16-joint/experiment.json').read_text())
    assert sha256(DATA)==spec['dataset_sha256']
    panel = for_hub(load(DATA),'flusight' if disease=='flu' else disease)
    state = panel['locations']!='US'
    pa,ch = PAIRS[disease][:2]
    rows, updates, weeks = [], [], []
    with np.load(reference(disease,season)) as f:
        np.testing.assert_array_equal(f['locations'],panel['locations'])
        dates = f['dates']
        assert (np.diff(dates[:,0])>np.timedelta64(0,'D')).all()
        for c,signal in enumerate(f['targets']):
            count = c==0
            a,b = [f[k][:,:,:,c,:][:,:,:,state].transpose(1,2,3,0) for k in (pa,ch)]
            path,usable = history_paths(panel,signal,season,dates[:,0],state,a)
            q = {pa:a,ch:b,'half':scale(.5*a+.5*b,1.,count)}
            for w in (.25,.5,1.):
                q[f'path-{w:g}'] = scale((1-w)*a+w*path,1.,count)
            for name,other,prior in [('weekly-neural',b,.5),('weekly-path',path,0.)]:
                q[name], trace = adaptive(a,other,dates,panel,signal,state,prior)
                updates.extend(dict(target=signal,season=season,model=name,**r) for r in trace)
            # Final observations, their availability and realized peaks enter only here.
            valid = f['mask'][:,:,c,:][:,:,state]
            obs = f['truth'][:,:,c,:][:,:,state]
            i,h,l = np.nonzero(valid)
            truth = obs[valid]
            peak = dates.ravel()[np.where(valid,obs,-np.inf).reshape(-1,usable.shape[1]).argmax(0)]
            near = abs((dates[i,h]-peak[l]).astype(int))<=14
            groups = dict(all=h>=0,eligible=usable[i,l],later=h>=2,eligible_later=(h>=2)&usable[i,l],
                          peak=near,late_peak=(h>=2)&near,summer=np.isin(pd.DatetimeIndex(dates[i,h]).month,[6,7,8]))
            groups.update({f'h{j}':h==j for j in range(4)})
            parent = loss(a[valid],truth)*(1 if count else 100)
            for name,v in q.items():
                result = scores(v[valid],truth,count)
                info = dict(target=signal,season=season,model=name)
                for group,mask in groups.items():
                    if mask.any():
                        rows.append(dict(**info,group=group,n=mask.sum(),**result[mask].mean().to_dict()))
                by = pd.DataFrame(dict(ref=dates[i,0],wis=result.wis,parent=parent,n=1)).groupby('ref').sum()
                left = by.sum()-by
                for day,r in by.iterrows():
                    weeks.append(dict(**info,reference=day.date(),n=int(r.n),wis=r.wis/r.n,
                                      omitted_change_pct=100*(left.loc[day,'wis']/left.loc[day,'parent']-1)))
    DEST.mkdir(parents=True,exist_ok=True)
    for key,values in [('scores',rows),('weights',updates),('issues',weeks)]:
        pd.DataFrame(values).to_csv(DEST/f'{disease}-{season}-{key}.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        run(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        for key in ['weights','issues','scores']:
            df = pd.concat(pd.read_csv(DEST/f'{d}-{s}-{key}.csv') for d,s in CASES)
            if key=='issues':
                from hub_weeks import summarize
                issues = df.rename(columns={'reference':'ref'}).assign(inputs='archived')
                ref = pd.read_csv(OUT/'rsv-training-errors-issues.csv')
                ref = ref.query("inputs=='archived' and model in ['w0-0','w0.5-0.5','w1-1']").copy()
                ref['model'] = ref.model.map({'w0-0':'rsv','w0.5-0.5':'half','w1-1':'neighbors'})
                check = ref.merge(issues,on=['season','ref','model','target','inputs'],validate='1:1')
                assert len(check)==len(ref)>0
                np.testing.assert_allclose(check[['n_x','wis_x']],check[['n_y','wis_y']])
                summarize(issues).to_csv(OUT/'hub-weeks-weekly.csv',index=False)
            df.to_csv(OUT/f'weekly-{key}.csv',index=False)
        print(df[df.group=='all'].pivot(index=['target','season','n'],columns='model',values='wis').round(5).to_string())
    else:
        for j,(d,s) in enumerate(CASES):
            print(j,d,s,'inputs ready' if reference(d,s).is_file() else 'waiting for strict replay',
                  'scored' if (DEST/f'{d}-{s}-issues.csv').is_file() else 'pending')

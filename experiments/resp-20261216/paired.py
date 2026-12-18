"""Score equal-seed mixtures and paired training differences on matched full-season tasks."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.experiment.planner import read_jobs, seed_state, replay_folder
from fall import OUT, scale, scores
from seasons import PAIRS, PROBLEM, read_model
from strict import DEST as FIXED, check, archived_rises


def rsv_trends(panel,fixed):
    """Use archived admission histories only, including for the gap-filled sensitivity."""
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    ref = fixed['dates'][:,0]
    history = ref[:,None]+7*np.arange(-4,0)
    i,j = np.searchsorted(issued,ref-3),np.searchsorted(days,history)
    np.testing.assert_array_equal(issued[i],ref-3)
    np.testing.assert_array_equal(days[j],history)
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    c = list(panel['target_names']).index('nhsn_rsv_admissions')
    x = panel['asof_targets'][i[:,None],j,:,c]
    current = np.isfinite(x[:,-1])
    np.testing.assert_array_equal(current,fixed['age'][:,0]==0)
    delta = x[:,2:].mean(1)-x[:,:2].mean(1)
    us = delta[:,fixed['locations']=='US']
    return dict(current_admissions=current,opposite_trend=delta*us<0,same_trend=delta*us>0)


def evaluate(root, job):
    runs = []
    for seed in job['seeds']:
        attempt, _, done = seed_state(root,job['scenario'],seed)
        assert done, (job['name'],seed)
        runs.append(attempt)
    assert len(runs)==len(set(runs))
    strict = [replay_folder(root,r,'archived') for r in runs]
    spec = json.loads((root/'problem.json').read_text())
    diseases = [d for d in PAIRS if f'nhsn_{d}_admissions' in spec['targets']]
    assert diseases
    cache = root/'paired'/job['name']
    cache.mkdir(parents=True,exist_ok=True)
    if root.name in ('rp16-rsv-context','rp16-rsv-delays','rp16-rsv-levels'):
        from chromantis.dataset.build import load, for_hub
        from chromantis.experiment.provenance import sha256
        meta = json.loads((root/'experiment.json').read_text())
        assert sha256(meta['dataset'])==meta['dataset_sha256']
        panel = for_hub(load(meta['dataset']),'rsv')
    rows, issues = [], []
    for season in PROBLEM.folds:
        fold = 'eval_'+season
        for r,s in zip(runs,strict):
            assert (s/'manifest.json').is_file()
            check(r/fold,s/fold)
        for view,paths in [('reported',runs),('archived',strict)]:
            files = [r/fold/'corrected'/'forecasts.npz' for r in paths]
            for disease in diseases:
                # The October RSV parent used 2025–26 reporting errors even in that test fold.
                # Compare against the November fits of the same recipes using training years only.
                baseline = FIXED/'rv-s-r01' if disease=='rsv' else FIXED
                with np.load(baseline/view/f'{disease}-{season}.npz') as fixed:
                    dates,locs,targets = fixed['dates'],fixed['locations'],fixed['targets']
                    if root.name in ('rp16-rsv-context','rp16-rsv-delays','rp16-rsv-levels'):
                        trends = rsv_trends(panel,fixed)
                        if root.name=='rp16-rsv-levels':
                            past = archived_rises(disease,season,fixed)
                    mix, members = read_model(files,dates[:,0],locs,targets,return_members=True)
                    np.savez_compressed(cache/f'{disease}-{season}-{view}.npz',q=mix,dates=dates,locations=locs,targets=targets)
                    for c,target in enumerate(targets):
                        count = c==0
                        mask = fixed['mask'][:,:,c]
                        i,h,l = np.nonzero(mask)
                        state = locs[l]!='US'
                        y = fixed['truth'][:,:,c][mask]
                        ref = dates[i,0]
                        age = fixed['age'][i,c,l]
                        # Use the same scorable weeks and outcomes for all held-out forecasts.
                        peak = dates.ravel()[np.where(mask,fixed['truth'][:,:,c],-np.inf).reshape(-1,len(locs)).argmax(0)]
                        near = np.abs((dates[i,h]-peak[l]).astype(int))<=14
                        parts = dict(states=state,US=~state,later=h>=2,peak=near,late_peak=near&(h>=2),
                                     fresh=age==0,stale=age>0,absent=age<0,
                                     summer=np.isin(pd.DatetimeIndex(dates[i,h]).month,[6,7,8]))
                        parts.update({f'h{j}':h==j for j in range(4)})
                        if root.name.startswith('rp16-flu-winter-') or root.name in ('rp16-flu-pulse','rp16-covid-pulse','rp16-rsv-pulse'):
                            import christmas
                            parts.update(christmas.groups(dates[i,h],h,season))
                        if root.name in ('rp16-rsv-context','rp16-rsv-delays','rp16-rsv-levels'):
                            parts.update({k:v[i,l] for k,v in trends.items()})
                            if root.name=='rp16-rsv-levels':
                                now = parts['current_admissions']
                                parts.update(current_rising_later=now & (h>=2) & np.isfinite(past[i,c,l]),
                                             current_h0=now & (h==0),current_later=now & (h>=2))
                        if root.name in ('rp16-covid-amplitude','rp16-covid-pulse','rp16-covid-anchor'):
                            fresh = fixed['age'][i,0,l]==0
                            parts.update(current_admissions=fresh,summer_current=fresh & np.isin(
                                pd.DatetimeIndex(ref).month,[6,7,8,9]))
                        if root.name in ('rp16-flu-forward','rp16-flu-wave-confirm','rp16-flu-delays','rp16-flu-gap-confirm','rp16-flu-synchrony','rp16-flu-release'):
                            # Use the archive's availability before retrospective fills in both views.
                            admissions,ed = fixed['age'][i,:,l].T
                            parts.update(both_current=(admissions==0)&(ed==0),
                                         ed_only_gap=(admissions==0)&(ed!=0),
                                         admissions_gap=admissions!=0)
                        if disease=='rsv' and season=='2024-2025':
                            parts['startup'] = ref < np.datetime64('2024-11-09')
                            parts['after-startup'] = ~parts['startup']
                        a,b = (fixed[k][:,:,:,c][:,mask].T for k in PAIRS[disease][:2])
                        q = mix[:,:,:,c][:,mask].T
                        models = dict(mixture=q, parent=a, challenger=b, half=scale((a+b)/2,1.,count),
                                      parent_plus_mixture=scale((a+q)/2,1.,count))
                        if disease=='flu':
                            models['calendar_free'] = fixed['flusight'][:,:,:,c][:,mask].T
                        for seed,member in zip(job['seeds'],members):
                            v = scale(member[:,:,:,c][:,mask].T,1.,count)
                            models[str(seed)] = v.clip(max=.25) if disease=='flu' and not count else v
                        for kind,p in models.items():
                            stat = scores(p,y,count)
                            details = dict(name=job['name'],season=season,inputs=view,target=target,kind=kind)
                            for group,take in parts.items():
                                if group!='US':
                                    take = take & state
                                if take.any():
                                    rows.append(dict(**details,group=group,n=take.sum(),**stat[take].mean().to_dict()))
                            if kind in ('mixture','parent_plus_mixture','half'):
                                by = stat[state].assign(ref=ref[state],n=1).groupby('ref')[['n','wis','logwis']].sum()
                                for day,r in by.iterrows():
                                    issues.append(dict(**details,ref=day.date(),n=int(r.n),wis_sum=r.wis,
                                                       logwis_sum=r.logwis if count else np.nan))
    pd.DataFrame(issues).to_csv(cache/'issues.csv',index=False)
    pd.DataFrame(rows).to_csv(cache/'scores.csv',index=False)
    print(job['name'],len(rows),'scores',flush=True)


def rank(root,jobs):
    study = json.loads((root/'study.json').read_text())
    data = pd.concat(pd.read_csv(root/'paired'/j['name']/'scores.csv',dtype={'kind':str}) for j in jobs)
    groups = ['season','inputs','target','group']
    assert data.groupby(groups).n.nunique().eq(1).all()
    assert data.groupby(groups).name.nunique().eq(len(jobs)).all()
    keys = ['name',*groups]
    seeds = data[data.kind.str.isdigit()].copy()
    assert seeds.groupby(keys).size().eq(len(study['seeds'])).all()
    # Compare each treatment to the same rate, decoder and seed without either training change.
    seeds['reference'] = seeds.name.map(study['parents']).fillna(seeds.name)
    paired = seeds.merge(seeds[['name',*groups,'kind','wis','logwis']].rename(columns={'name':'reference'}),
                         on=['reference',*groups,'kind'],suffixes=('','_base'),validate='m:1')
    assert len(paired)==len(seeds)
    paired['delta'] = paired.wis-paired.wis_base
    paired['log_delta'] = paired.logwis-paired.logwis_base
    stats = paired.groupby(keys).agg(seed_mean=('wis','mean'),seed_sd=('wis','std'),reference=('reference','first'),
                                     delta=('delta','mean'),delta_sd=('delta','std'),log_delta=('log_delta','mean'),
                                     log_delta_sd=('log_delta','std')).reset_index()
    summary = data[~data.kind.str.isdigit()].merge(stats,on=keys,validate='m:1')
    summary.loc[summary.kind!='mixture',stats.columns[len(keys):]] = np.nan
    summary.to_csv(OUT/f'{root.name}-paired.csv',index=False)
    q = summary[(summary.kind=='mixture') & (summary.group=='states') & (summary.inputs=='archived')]
    print(q.groupby(['target','season'])[['name','wis']].apply(lambda v:v.nsmallest(3,'wis')).to_string())


if __name__=='__main__':
    root = Path('data/experiments')/sys.argv[1]
    jobs = read_jobs(root)
    if sys.argv[2]=='collect':
        job = jobs[int(sys.argv[3])]
        evaluate(root,job)
        if root.name=='rp16-flu-forward':
            import flu_forward
            flu_forward.collect(root,job)
    elif sys.argv[2]=='rank':
        rank(root,jobs)
        from hub_weeks import study
        study(root.name)
        from outage_switch import STUDIES, summarize
        if root.name in STUDIES:
            summarize(root.name)
        if root.name in ('rp16-flu-delays','rp16-flu-gap-confirm'):
            from gap_blend import analyze
            analyze(root.name)
        if root.name=='rp16-flu-wave-confirm':
            from transfer_blend import analyze
            analyze(root.name)
        if root.name=='rp16-flu-forward':
            import flu_forward
            flu_forward.rank(root,jobs)
        if root.name=='rp16-flu-release':
            import flu_release
            flu_release.evaluate(root.name)
        if root.name in ('rp16-joint','rp16-cross','rp16-flu','rp16-rsv-context','rp16-rsv-delays','rp16-rsv-levels'):
            from factorial import analyze
            if root.name!='rp16-cross':
                analyze(root.name.removeprefix('rp16-'))
            if root.name in ('rp16-joint','rp16-cross') and all((OUT/f'rp16-{s}-paired.csv').exists() for s in ('joint','cross')):
                analyze('cross')
    else:
        print(len(jobs),'configurations,',sum((root/'paired'/j['name']/'scores.csv').is_file() for j in jobs),'scored')

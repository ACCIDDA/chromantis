"""Replay four-season research fits on frozen 2026–27 issues. Never export Hub files."""
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from chromantis.experiment.planner import read_jobs, seed_state
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
import count_noise
from fall import LEVELS, OUT, ROOT, scores
from fall_inputs import DAYS, REFERENCE, SEASON, snapshots
from fall_tasks import benchmark, views
from issue_uncertainty import compare
from seasons import phase, read_model
from trajectory import direction, metrics


def load_fit(root,job,seed):
    import torch
    from chromantis.experiment.fit import ForecastSlice
    from chromantis.model.network import load_model

    run,_,done = seed_state(root,job['scenario'],seed)
    assert done
    fold = run/f'eval_{SEASON}'
    meta = json.loads((fold/'manifest.json').read_text())
    problem = Problem.load(root/'problem.json')
    scenario = Scenario.from_string(job['scenario'])
    assert meta['problem_sha256']==problem.hash and meta['scenario']==scenario.scenario_string
    assert meta['seed']==seed and meta['held_out_season']==SEASON and meta['eval_members']==512
    assert meta['fold']['training_seasons']==[f'{y}-{y+1}' for y in range(2022,2026)]
    assert scenario.forecast_view=='corrected' and scenario.reconstruction_labels
    assert not problem.covariate_names(scenario.covariate_set) and scenario.lookback==12
    model = load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
    model = ForecastSlice(model,problem.future_indices(scenario))
    with (fold/'nowcaster.pkl').open('rb') as stream:
        corrector = pickle.load(stream)
    return model,corrector,problem,scenario


def predict(model,corrector,scenario,ep,seed):
    import torch
    from chromantis.experiment.training import evaluate
    assert not ep['target_available'].any() and not ep['filled'].any()
    with TemporaryDirectory() as folder:
        torch.manual_seed(seed+1000)
        evaluate(model,corrector.apply_batch([ep]),512,'cpu',Path(folder),keep_samples=True)
        with np.load(Path(folder)/'forecasts.npz') as f:
            assert not f['mask'].any() and f['forecast_cutoff_utc'][0]==ep['forecast_cutoff_utc']
            np.testing.assert_array_equal(f['target_dates'][0],ep['target_dates'])
            np.testing.assert_array_equal(f['quantile_levels'],LEVELS)
            assert ('samples' in f)==(scenario.decoder=='growth')
            return {k:f[k] for k in ['quantiles','samples'] if k in f}


def replay(root,disease,job,seed):
    model,corrector,problem,scenario = load_fit(root,job,seed)
    saved = {}
    for view in views(disease):
        eps = snapshots(disease,view)
        assert eps[0]['input_names']==problem.input_names(scenario.input_set)
        assert eps[0]['target_names']==problem.targets
        results = []
        for ep in eps:
            assert not ep['target_available'].any() and not ep['filled'].any()
            # The November 11 issue is the only change in the Thursday replay.
            key = ep['forecast_cutoff_utc']
            if key not in saved:
                saved[key] = predict(model,corrector,scenario,ep,seed)
            results.append(saved[key])
        dest = root/'fall'/job['name']/view
        dest.mkdir(exist_ok=True,parents=True)
        values = {k:np.concatenate([r[k] for r in results],axis=int(k=='quantiles')) for k in results[0]}
        assert all(np.isfinite(x).all() for x in values.values())
        temp = dest/f's{seed}.tmp.npz'
        np.savez_compressed(temp,**values,locations=eps[0]['locations'],target_names=problem.targets,
            target_dates=[e['target_dates'] for e in eps],cutoffs=[e['forecast_cutoff_utc'] for e in eps],
            seed=seed,quantile_levels=LEVELS,scenario=job['scenario'])
        temp.replace(dest/f's{seed}.npz')
    assert len(saved)==len(DAYS)+len(views(disease))-1
    print(job['name'],seed,len(saved),'distinct forecasts',flush=True)


def recent_rise(eps,age):
    # Use the last four available consecutive reports, accepting a one-week delay.
    x = np.stack([np.where(e['available'][-5:],e['values'][-5:],np.nan) for e in eps])
    np.testing.assert_array_equal(np.isfinite(x[:,-1]),age==0)
    np.testing.assert_array_equal(np.isfinite(x[:,-2]) & ~np.isfinite(x[:,-1]),age==1)
    recent = np.where(age[:,None]==0,x[:,1:],x[:,:4])
    start = recent[:,:2].mean(1)
    delta = recent[:,2:].mean(1)-start
    rise = np.isin(age,[0,1]) & (delta>=np.maximum(.1*start,np.array([5.,.0005])[:,None]))
    return np.where(rise,delta,np.nan)


def path_scores(samples,fixed,info):
    blocks = []
    for i,day in enumerate(fixed['dates'][:,0]):
        for c,target in enumerate(fixed['targets']):
            take = fixed['mask'][i,:,c].all(0)
            if not take.any():
                continue
            x = samples[i,:,:,c].transpose(2,0,1)[take]
            y = fixed['truth'][i,:,c].T[take]
            s = metrics(x,y,c==0)
            if len(y[0])==4 and target=='nhsn_covid_admissions':
                s = s.assign(**count_noise.movement(x,y,c==0))
            if 'past' in fixed:
                past = fixed['past'][i,c,take]
                rise = np.isfinite(past)
                s['rising'] = rise
                if rise.any():
                    for key,values in direction(x[rise],y[rise],past[rise],c==0).items():
                        s.loc[rise,key] = values.astype(float)
            blocks.append(s.assign(**info,ref=day,target=target,location=fixed['locations'][take]))
    return pd.concat(blocks,ignore_index=True)


def reference_draws(disease,view,fixed):
    """Recover the 16-seed fixed network's joint paths on exactly the same issue window."""
    name = REFERENCE[disease]
    eps = snapshots(disease,view)
    day_draws = []
    for i,day in enumerate(DAYS):
        source = ROOT/name/day
        if disease!='flu' and day=='2026-11-11':
            label = 'strict' if view=='archived' else 'thursday'
            source = Path(f'data/experiments/rp16-{label}-fall')/name
        files = sorted(source.glob('*/s*/forecasts.npz'))
        assert [p.parent.name for p in files]==[f's{s}' for s in range(42,58)]
        weekly_q = read_model(files,fixed['dates'][i:i+1,0],fixed['locations'],fixed['targets'])
        np.testing.assert_allclose(weekly_q[:,0],fixed[name][:,i],atol=1e-9)
        members = []
        for file in files:
            with np.load(file) as f:
                assert f['forecast_cutoff_utc'][0]==eps[i]['forecast_cutoff_utc']
                np.testing.assert_array_equal(f['locations'],fixed['locations'])
                np.testing.assert_array_equal(f['target_dates'][0].astype('datetime64[D]'),fixed['dates'][i])
                ix = [list(f['target_names']).index(t) for t in fixed['targets']]
                members.append(np.take(f['samples'][0],ix,axis=2))
        day_draws.append(np.concatenate(members,axis=0))
    return np.stack(day_draws)


def summarize_paths(x,folder,disease,view,fixed,name,seeds):
    assert x.shape==(len(DAYS),len(seeds)*512,4,2,52) and np.isfinite(x).all()
    x[:,:,:,0] = np.floor(x[:,:,:,0]+.5)
    x[:,:,:,1] = x[:,:,:,1].clip(0,.25 if disease=='flu' else 1.)
    keep = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'examples.npz',samples=x[:,keep],seeds=seeds,member=keep,
                        **{k:fixed[k] for k in ['locations','dates','targets','mask','truth']})
    return path_scores(x,fixed,dict(inputs=view,model=name))


def sampled_quantiles(x):
    """Quantiles of the actual pooled paths, without interpolating seed CDFs."""
    q = np.stack([np.quantile(day,LEVELS,axis=0) for day in x],axis=1)
    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
    return q


def weekly(q,fixed,info,holiday=False):
    rows,issues = [],[]
    for c,target in enumerate(fixed['targets']):
        mask = fixed['mask'][:,:,c]
        i,h,l = np.nonzero(mask)
        locs = fixed['locations'][l]
        state = locs!='US'
        y = fixed['truth'][:,:,c][mask]
        result = scores(q[:,:,:,c][:,mask].T,y,c==0)
        age = fixed['age'][i,c,l]
        both = (fixed['age'][i,:,l]==0).all(1)
        groups = dict(states=state,US=~state,fresh=state&(age==0),stale=state&(age>0),
                      both_fresh=state&both,either_gap=state&~both,
                      absent=state&(age<0),later=state&(h>=2),latest_three=state&(i>=len(fixed['dates'])-3))
        groups.update({f'h{j}':state&(h==j) for j in range(4)})
        if holiday:
            import christmas
            masks = christmas.groups(fixed['dates'][i,h],h,info['season'])
            groups.update({k:state&take for k,take in masks.items()})
        if 'past' in fixed:
            rising = state & np.isfinite(fixed['past'][i,c,l])
            current = state & (fixed['age'][i,0,l]==0)
            groups.update(rising=rising,rising_h0=rising&(h==0),rising_later=rising&(h>=2),
                          delayed_rise=rising&(age==1),
                          current_admissions=current,current_h0=current&(h==0),current_later=current&(h>=2),
                          admissions_gap=state&~current,ed_only_gap=current&(fixed['age'][i,1,l]!=0))
        # Short fall windows cannot identify the peak of the complete season.
        if len(fixed['dates'])>=50:
            groups.update({k:state&take for k,take in phase(fixed['dates'][i,h],locs,y).items()})
        for group,take in groups.items():
            if take.any():
                rows.append(dict(**info,target=target,group=group,n=take.sum(),**result[take].mean().to_dict()))
        by = result[state].assign(ref=fixed['dates'][i[state],0]).groupby('ref')
        issues.append(by[['wis','logwis']].mean().assign(**info,target=target,n=by.size()).reset_index())
    return rows,issues


def fixed_margins(disease,fixed):
    """Use the same weekly forecasts for every trajectory template, independent of outcomes."""
    if disease=='flu':
        from blend_paths import margins, fall_trees
        q = margins(fixed,fall_trees(fixed))
        return {m:q[m] for m in ['half','half_gaps','tree']}
    if disease=='covid':
        counts,ed = 'covid','half'
    else:
        assert disease=='rsv'
        counts,ed = 'half','neighbors'
    mixed = fixed[counts].copy()
    mixed[:,:,:,1] = fixed[ed][:,:,:,1]
    return {'half':fixed['half'],f'{counts}_admissions_{ed}_ed':mixed}


def projected(x,folder,view,fixed,template,seeds,forecasts):
    """Change the weekly scale of each complete path. Keep the same members across weeks and outcomes."""
    from blend_paths import match_quantiles, smooth_orders, SMOOTH
    ids = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
    examples,stats,links = {},[],[]
    for i,day in enumerate(x):
        order = np.argsort(day,axis=0,kind='stable')
        window = {k:fixed[k][i:i+1] for k in ['dates','mask','truth']}
        window.update({k:fixed[k] for k in ['targets','locations']})
        if 'past' in fixed:
            window['past'] = fixed['past'][i:i+1]
        orders = {'intact':order}
        if 'half_gaps' in forecasts:
            orders.update(smooth_orders(order,{'trend':SMOOTH['trend']}))
        for name,q in forecasts.items():
            for method,ranks in orders.items():
                if method!='intact' and name not in ('half_gaps','ed_trees','gap_blend','wider_rises',
                                                     'current_ed','split_wide','combined','lift20',
                                                     'current_ed_slow','lift20_slow'):
                    continue
                samples = match_quantiles(ranks,q[:,i])
                variants = {method:samples}
                if name=='scaled_quarter':
                    import covid_link
                    # Compare coupling choices at the primary weekly forecast.
                    # Only complete current-report windows enter the joint diagnostics.
                    date = fixed['dates'][i,0]
                    variants.update((k,z) for k,z in covid_link.variants(samples,date,confirm=True)
                                    if k in ('short','short_drift','shared'))
                    links.extend(dict(inputs=view,template=template,**row)
                                 for row in covid_link.evaluate(samples,fixed,i,confirm=True))
                for label,z in variants.items():
                    if label!=method:
                        np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=0),q[:,i])
                    examples.setdefault(name+'__'+label,[]).append(z[ids])
                    if window['mask'][0].all(0).any():
                        info = dict(inputs=view,template=template,margin=name,ordering=label)
                        stats.append(path_scores(z[None],window,info))
    folder.mkdir(parents=True,exist_ok=True)
    if links:
        pd.DataFrame(links).to_csv(folder/'link.csv',index=False)
    np.savez_compressed(folder/'matched.npz',**{k:np.stack(v) for k,v in examples.items()},
                        seeds=seeds,member=ids,template=template,levels=LEVELS,
                        **{k:fixed[k] for k in ['locations','dates','targets','mask','truth','age']})
    return pd.concat(stats,ignore_index=True)


def wider_rises(q,past):
    """Pilot choice for flu admissions. Widen weeks two and three on the log1p scale."""
    result = q.copy()
    counts = q[:,:,2:,0]
    logq = np.log1p(counts)
    median = logq[len(LEVELS)//2]
    revised = np.floor(np.expm1(median+1.2*(logq-median)).clip(min=0)+.5)
    result[:,:,2:,0] = np.where(np.isfinite(past[:,0,None,:]),revised,counts)
    np.testing.assert_array_equal(q[len(LEVELS)//2],result[len(LEVELS)//2])
    return result


def flu_blends(fixed,forecasts,models,season=SEASON,view='archived'):
    from ed_trees import forecasts as ed_forecasts
    from gap_blend import combination
    trees = ed_forecasts(season,view,fixed)
    forecasts['ed_trees'] = trees['mix']
    # The ED benchmark uses the longer fits with the wider outer tails.
    forecasts['tree'] = forecasts['tree'].copy()
    forecasts['tree'][:,:,:,1] = trees['tails'][:,:,:,1]
    # Keep the two weekly distributions fixed for every sampled trajectory comparison.
    q = trees['mix'].copy()
    for c,name in enumerate(('base.weekly.both','base.weekly.ed')):
        q[:,:,:,c] = combination(fixed,forecasts,trees,models[name])[:,:,:,c]
    forecasts['gap_blend'] = q
    forecasts['wider_rises'] = wider_rises(q,fixed['past'])


def flu_finalists(fixed,forecasts,models,season=SEASON):
    from flu_release import recipes
    from flu_floor import rising, lift
    active = rising(fixed,season)
    for rate,suffix in [('base',''),('slow','_slow')]:
        prefix = rate+'.weekly.'
        # Only the equal B7/holiday admissions when both reports are current
        # carry over from gap_blend. That branch is independent of learning rate.
        args = fixed,forecasts['tree'],forecasts['gap_blend']
        q = recipes(*args,models[prefix+'donor_ed'],models[prefix+'rare'])
        forecasts['current_ed'+suffix] = q['current_ed']
        forecasts['lift20'+suffix] = lift(q['current_ed'],active)
        if rate=='base':
            combined = models[prefix+'donor_rare']
            forecasts['combined'] = recipes(*args,combined,combined)['current_ed']
            forecasts['split_wide'] = q['split_wide']


PAIR = dict(flu=('weekly.donor_ed','weekly.rare'),rsv=('half.original','near.original'))


def flu_outage(fixed):
    """One national choice for both targets, all locations and the entire path."""
    assert fixed['locations'][-1]=='US' and len(fixed['locations'])==52
    return (fixed['age'][:,0,:-1]==0).sum(axis=1)<26


def native_pool(folder,view,fixed,rate,pool,inputs,disease):
    sources = [rate+'.'+k for k in PAIR[disease]]
    seeds = inputs[sources[0]][2]
    np.testing.assert_array_equal(seeds,inputs[sources[1]][2])
    x = np.concatenate([pool.pop(k) for k in sources],axis=1)
    n = len(seeds)*512
    assert x.shape==(len(DAYS),2*n,4,2,52)
    ids = np.random.default_rng(968).choice(n,128,replace=False)[:64]
    keep = np.r_[ids,n+ids]
    q = sampled_quantiles(x)
    name = 'native_pair' if rate=='base' else 'native_pair_slow'
    np.savez_compressed(folder/f'{view}-{name}.npz',samples=x[:,keep],sources=sources,
                        seeds=seeds,member=keep,q=q,levels=LEVELS,
                        **{k:fixed[k] for k in ['locations','dates','targets','mask','truth','age']})
    return name,q,path_scores(x,fixed,dict(inputs=view,model=name))


def rsv_finalists(fixed,forecasts,models):
    from rsv_mix import mixtures
    primary = 'base.half.original'
    blends = mixtures(fixed,models[primary],forecasts['tree'])
    np.testing.assert_array_equal(blends['previous'],forecasts['half_admissions_neighbors_ed'])
    for k in ('previous_fallback','neural','split','short_gap','equal','quarter'):
        forecasts['rsv_'+k] = blends[k]
    for name,q in models.items():
        if name.startswith(('base.','slow.')) and name!=primary:
            forecasts['short_gap.'+name] = mixtures(fixed,q,forecasts['tree'])['short_gap']


def missed_release(fixed,q):
    """Extend weekly quantiles only. Complete paths still use today's GRU ranks.

    Require a missed admission release and no newer week for the specific
    target since the previous current forecast. Older weeks can be revised.
    """
    from rsv_carry import extend, rounded
    carry = q.copy()
    age = fixed['age']
    take = (age[1:]==1)&(age[:-1]==0)&(age[1:,:1]==1)
    ix = np.flatnonzero(take.any((1,2)))+1
    if len(ix):
        np.testing.assert_array_equal(fixed['dates'][ix,:3],fixed['dates'][ix-1,1:])
        old = extend(q[:,ix-1],1,True)
        np.testing.assert_array_equal(old[:,:,:3],q[:,ix-1,1:])
        carry[:,ix] = np.where(take[ix-1,None],old,q[:,ix])
    return dict(carry=carry,carry_half=rounded((carry+q)/2))


def respiratory_blends(disease,view,fixed,forecasts,season=SEASON):
    """Select the same tree forecasts for every neural trajectory template."""
    folder = Path('data/experiments/rp16-resp-trees-confirm')/f'{disease}-{season}'
    source = 'archived' if view=='reported' else view
    with np.load(folder/f'{source}-paths.npz') as saved:
        for k in ('locations','targets','dates','age'):
            np.testing.assert_array_equal(saved[k],fixed[k])
    with np.load(folder/f'{view}-weekly.npz') as saved:
        np.testing.assert_array_equal(saved['parent'],fixed[disease])
        np.testing.assert_array_equal(saved['half'],fixed['half'])
        forecasts['tree'] = saved['outages-7']
        forecasts['tree_parent'] = saved['outages-7+parent']
        if disease=='covid':
            from covid_ed import weekly_models, delayed_rises
            staged = weekly_models(fixed,saved)['later_equal'].swapaxes(0,1)
            for key,label in [('parent','covid_admissions_tree_ed'),('trend-0.5','tilted_admissions_tree_ed')]:
                q = saved[key].copy()
                q[:,:,:,1] = forecasts['tree'][:,:,:,1]
                forecasts[label] = q
                staged_q = q.copy()
                staged_q[:,:,:,1] = staged
                forecasts[label.replace('tree_ed','staged_ed')] = staged_q
            from covid_weight import forecasts as scaled
            for key,q in scaled(forecasts['covid_admissions_staged_ed'],fixed,season,view):
                if key in ('quarter','equal','trees'):
                    forecasts['scaled_'+key] = q
            # Keep the pure-tree benchmark free of the staged ED blend.
            forecasts['scaled_trees'][:,:,:,1] = forecasts['tree'][:,:,:,1]
            forecasts.update(delayed_rises(fixed,forecasts['scaled_quarter'],forecasts['tree']))


def rank(root,disease,jobs):
    rows,issues,paths = [],[],[]
    matched = []
    base = ['b7' if disease=='flu' else disease,REFERENCE[disease],'half','submitted']
    if disease=='flu':
        base.append('flusight')
    for view in views(disease):
        with np.load(benchmark(disease,view)) as data:
            fixed = dict(data)
        models = {k:fixed[k] for k in base}
        ref = REFERENCE[disease]
        eps = snapshots(disease,view)
        fixed['past'] = recent_rise(eps,fixed['age'])
        expected = [e['forecast_cutoff_utc'] for e in eps]
        forecasts = fixed_margins(disease,fixed)
        inputs = {}
        for job in jobs:
            name = job['name']
            assert name not in models and name not in forecasts
            folder = root/'fall'/name/view
            files = [folder/f's{seed}.npz' for seed in job['seeds']]
            for file,seed in zip(files,job['seeds']):
                with np.load(file) as f:
                    assert f['seed']==seed and f['scenario']==job['scenario']
                    np.testing.assert_array_equal(f['cutoffs'],expected)
            models[name] = read_model(files,fixed['dates'][:,0],fixed['locations'],fixed['targets'])
            if Scenario.from_string(job['scenario']).decoder=='growth':
                inputs[name] = folder,files,job['seeds']
        if disease=='flu':
            flu_blends(fixed,forecasts,models)
            flu_finalists(fixed,forecasts,models)
        else:
            respiratory_blends(disease,view,fixed,forecasts)
            if disease=='rsv':
                rsv_finalists(fixed,forecasts,models)
            primary = 'rsv_short_gap' if disease=='rsv' else 'scaled_quarter'
            forecasts.update(missed_release(fixed,forecasts[primary]))
        for name,q in forecasts.items():
            if name in models:
                np.testing.assert_array_equal(q,models[name])
            models[name] = q
        # Keep exact weekly forecasts alongside the unaltered 128-member excerpts.
        np.savez_compressed(root/'fall'/f'{view}-quantiles.npz',**forecasts,levels=LEVELS,
                            **{k:fixed[k] for k in ('locations','targets','dates','age','past')})
        def evaluate(x,folder,name,seeds):
            # Use continuous ranks before rounding the native admission draws.
            matched.append(projected(x,folder,view,fixed,name,seeds,forecasts))
            paths.append(summarize_paths(x,folder,disease,view,fixed,name,seeds))
            # summarize_paths has now rounded counts and clipped shares.
            models['draws.'+name] = sampled_quantiles(x)
        evaluate(reference_draws(disease,view,fixed),root/'fall'/ref/view,ref,list(range(42,58)))
        pool = {}
        for name,(folder,files,seeds) in inputs.items():
            draws = []
            for file in files:
                with np.load(file) as f:
                    assert f['samples'].shape==(len(DAYS),512,4,2,52)
                    draws.append(f['samples'])
            x = np.concatenate(draws,axis=1)
            del draws
            evaluate(x,folder,name,seeds)
            if (disease in PAIR and name.partition('.')[2] in PAIR[disease]) or (
                    disease=='flu' and name.endswith('.weekly.ed')):
                pool[name] = x
            del x
        if disease in PAIR:
            for rate in ('base','slow'):
                if disease=='flu':
                    late = flu_outage(fixed)
                    sources = [rate+'.weekly.ed',rate+'.weekly.rare']
                    seeds = inputs[sources[0]][2]
                    np.testing.assert_array_equal(seeds,inputs[sources[1]][2])
                    z = pool.pop(sources[0])
                    z[late] = pool[sources[1]][late]
                    key = 'native_switch' if rate=='base' else 'native_switch_slow'
                    models[key] = sampled_quantiles(z)
                    paths.append(path_scores(z,fixed,dict(inputs=view,model=key)))
                    ids = np.random.default_rng(968).choice(z.shape[1],128,replace=False)
                    np.savez_compressed(root/'fall'/f'{view}-{key}.npz',samples=z[:,ids],member=ids,
                        source=np.array(sources)[late.astype(int)],seeds=seeds,q=models[key],levels=LEVELS,
                        **{k:fixed[k] for k in ['locations','dates','targets','mask','truth','age']})
                    del z
                name,q,stats = native_pool(root/'fall',view,fixed,rate,pool,inputs,disease)
                models[name] = q
                paths.append(stats)
        for name,q in models.items():
            r,w = weekly(q,fixed,dict(inputs=view,model=name))
            rows.extend(r)
            issues.extend(w)
    if disease=='covid':
        links = pd.concat(pd.read_csv(root/'fall'/name/view/'link.csv')
                          for name in (ref,*inputs) for view in views(disease))
        links.to_csv(OUT/f'{root.name}-link.csv',index=False)
    data = pd.concat(matched,ignore_index=True)
    keys = ['inputs','target','margin','ordering','ref','location']
    assert not data.duplicated(keys+['template']).any()
    assert data.groupby(keys).template.nunique().eq(data.template.nunique()).all()
    data.to_csv(root/'fall'/'matched-path-scores.csv.gz',index=False)
    by = data.assign(area=np.where(data.location=='US','US','states')).groupby(
        ['inputs','target','area','margin','ordering','template'])
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/f'{root.name}-matched-paths.csv')
    pairs = [(name,b) for name in models if name not in base for b in base]
    # Measure any weekly cost of using the native samples compared
    # with the seed mixture and with the pooled quantile trees.
    for name in models:
        if name.startswith('draws.'):
            pairs.append((name,'tree'))
            if name[6:] not in base:
                pairs.append((name,name[6:]))
    for name in forecasts:
        if name not in base and name!='tree':
            pairs.append((name,'tree'))
    if disease=='flu':
        pairs.extend([('wider_rises','gap_blend'),('gap_blend','ed_trees'),('gap_blend','half_gaps'),
                      ('gap_blend','base.weekly.ed'),('gap_blend','base.weekly.both')])
        pairs.extend((k,'current_ed') for k in ('split_wide','combined','current_ed_slow'))
        for suffix in ('','_slow'):
            pairs.append(('current_ed'+suffix,'gap_blend'))
            pairs.append(('lift20'+suffix,'current_ed'+suffix))
            pairs.extend((m+suffix,k) for m in ('native_pair','native_switch') for k in
                         ('tree','current_ed'+suffix,'lift20'+suffix,'gap_blend'))
            pairs.append(('native_switch'+suffix,'native_pair'+suffix))
    if disease=='covid':
        pairs.extend([(k,'scaled_trees') for k in ('scaled_quarter','scaled_equal')])
        pairs.extend((k,'scaled_quarter') for k in ('lag_scale','lag_mix'))
        pairs.append(('scaled_quarter','scaled_equal'))
        pairs.extend((k,'scaled_quarter') for k in models if k.startswith('draws.'))
    if disease=='rsv':
        pairs.extend(('rsv_split',k) for k in ('rsv_short_gap','rsv_previous_fallback','rsv_neural','base.half.original',
                                                'half_admissions_neighbors_ed','tree_parent'))
        pairs.extend((k,primary) for k in models if k.startswith(('draws.','short_gap.','native_pair')))
        pairs.extend((k,'tree') for k in ('native_pair','native_pair_slow'))
    if disease in ('covid','rsv'):
        pairs.extend((k,primary) for k in ('carry','carry_half'))
    assert len(pairs)==len(set(pairs))
    write_scores(root,rows,issues,paths,pairs)


def write_scores(root,rows,issues,paths,pairs):
    uncertainty = []
    summary = pd.DataFrame(rows)
    weeks = pd.concat(issues)
    for (view,target),g in weeks.groupby(['inputs','target']):
        for metric in ['wis','logwis']:
            if g[metric].notna().all():
                uncertainty.extend(compare(g,pairs,metric,inputs=view,target=target))
    if paths:
        data = pd.concat(paths,ignore_index=True)
        data.to_csv(root/'fall'/'path-scores.csv.gz',index=False)
        by = data.assign(area=np.where(data.location=='US','US','states')).groupby(['model','inputs','target','area'])
        stats = by.mean(numeric_only=True).assign(n=by.size())
        if 'rising' in data:
            stats['n_rising'] = by.rising.sum()
        stats.to_csv(OUT/f'{root.name}-paths.csv')
    summary.to_csv(OUT/f'{root.name}-weekly.csv',index=False)
    weeks.to_csv(OUT/f'{root.name}-issues.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/f'{root.name}-uncertainty.csv',index=False)
    print(summary.query("group=='states'").pivot(index=['target','inputs','n'],columns='model',values='wis').round(5).to_string())


if __name__=='__main__':
    action,study = sys.argv[1:3]
    root = Path('data/experiments')/study
    disease = study.split('-')[1]
    jobs = read_jobs(root)
    tasks = [(j,seed) for j in jobs for seed in j['seeds']]
    if action=='collect':
        replay(root,disease,*tasks[int(sys.argv[3])])
    elif action=='rank':
        rank(root,disease,jobs)
    else:
        todo = [i for i,(j,s) in enumerate(tasks) if any(not
                (root/'fall'/j['name']/v/f's{s}.npz').is_file() for v in views(disease))]
        print(len(tasks),'members,',len(todo),'remaining')
        print(','.join(map(str,todo)))

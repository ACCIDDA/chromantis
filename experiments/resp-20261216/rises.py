"""Predict whether a rise visible at issue time will reverse, slow or continue at least as fast."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset.build import for_hub, load
from chromantis.experiment.planner import read_jobs
from chromantis.experiment.provenance import sha256
from blend_paths import SMOOTH, margins, match_quantiles, smooth_orders
from coupling import tree_quantiles
import count_noise
from fall import LEVELS, OUT
from issue_uncertainty import compare
import peak_lag
import synchrony
from rank_sensitivity import variants
from refit import fixed_margins, respiratory_blends, weekly, wider_rises
from seasons import PAIRS, PROBLEM
from strict import DEST as STRICT
from trajectory import direction, draw_bank, files, metrics

DISEASE = os.environ['RISES']
STUDY = STRICT.with_name(dict(flu='rp16-flu-confirm',rsv='rp16-rsv-paths',covid='rp16-covid-turns')[DISEASE])
RATES = ('base','slow')
if os.getenv('RSV_CONTEXT')=='1':
    assert DISEASE=='rsv'
    STUDY = STRICT.with_name('rp16-rsv-context')
    RATES = ('base','slow','base-masked','slow-masked')
GAPS = os.getenv('FLU_GAPS')
if GAPS:
    assert DISEASE=='flu' and GAPS in ('delays','gap-confirm','synchrony','release')
    STUDY = STRICT.with_name('rp16-flu-'+GAPS)
ROOT = STUDY/'rises'
CASES = [(s,v,r) for s in PROBLEM.folds for v in ('archived','reported') for r in RATES]
METHODS = ['previous','new_weekly','ed_paths','both_paths'] if GAPS else ['usual','changes','equal_paths','trend']
# Selected on the 128 saved draws from the earlier delay experiment. Add a
# quarter of each target's rank slope, or only a quarter of the other slope.
SLOPES = {'shared_trend':('shared',.5),'other_trend':('other',.25)} if GAPS=='gap-confirm' else {}
METHODS.extend(SLOPES)
if GAPS=='gap-confirm':
    METHODS.extend(['wider_rises','christmas'])
NOISE = count_noise.METHODS if DISEASE=='covid' else []
METHODS.extend(NOISE)
EXTRA = []
MOVEMENT = os.getenv('COVID_MOVEMENT')=='1'
SCALED = ('quarter','equal')
if MOVEMENT:
    assert DISEASE=='covid'
    STUDY = STRICT.with_name('rp16-covid-movement')
    ROOT = STUDY/'rises'
    EXTRA = ['noise','pairs_light','pairs_heavy','move_light','move','move_heavy','split','both']
elif DISEASE=='covid':
    # Distinguish independent weekly variation from the loss on signed changes.
    EXTRA = ['noise','light']
METHODS.extend(EXTRA)
if MOVEMENT:
    METHODS.extend([*count_noise.DRIFTS,'changes_half'])
    METHODS.extend(f'{k}_{m}' for k in SCALED for m in ('changes','random_trend','shared_slope'))
    METHODS.extend(['lag_scale','lag_mix'])
if GAPS=='synchrony':
    LOSSES = ['baseline','local','collective','light','mixed','heavy']
    METHODS = LOSSES + [k+'_fixed' for k in LOSSES[1:]] + [k+'_native' for k in LOSSES]
if GAPS=='release':
    RELEASE = ['prior','prior_wide','current_ed','split','split_wide','simple','combined','tree']
    RELEASE += ['lift20','holiday_levels','holiday_split','january','january_full']
    METHODS = RELEASE+['donor_paths','combined_paths','native_pair','native_switch']


def templates(rate):
    if GAPS=='release':
        return [f'{rate}.weekly.{k}' for k in ('ed','donor_ed','donor_rare','rare')]
    if GAPS=='synchrony':
        return [f'{rate}.weekly.ed.{k}' for k in LOSSES]
    if DISEASE=='covid':
        stem = rate if STUDY.name=='rp16-covid-movement' else f'growth.{rate}.paths'
        return [stem+'.'+k for k in ['usual','changes',*EXTRA]]
    if GAPS:
        return [f'{rate}.weekly.{k}' for k in ('usual','ed','both')]
    if STUDY.name=='rp16-rsv-context':
        mode = 'near' if rate.endswith('-masked') else 'unmasked'
        return [f"{rate.split('-')[0]}.code4.{loss}.{mode}" for loss in ['usual','changes']]
    return dict(flu=[f'{rate}.shared.change0',f'{rate}.weekly.change2'],
                rsv=[f'turn.{rate}.usual',f'turn.{rate}.changes'])[DISEASE]


def prefix(panel,fixed):
    # Always use real archived values to define the comparison, including in the filled replay.
    np.testing.assert_array_equal(panel['locations'],fixed['locations'])
    dates = fixed['dates'][:,0]
    history = dates[:,None]+7*np.arange(-5,0)
    issued = panel['issuance_dates'].astype('datetime64[D]')
    days = panel['dates'].astype('datetime64[D]')
    ix,h = np.searchsorted(issued,dates-3),np.searchsorted(days,history)
    np.testing.assert_array_equal(issued[ix],dates-3)
    np.testing.assert_array_equal(days[h],history)
    c = [list(panel['target_names']).index(n) for n in fixed['targets']]
    x = panel['asof_targets'][ix[:,None],h][:,:,:,c].transpose(0,1,3,2)
    age = fixed['age']
    np.testing.assert_array_equal(np.isfinite(x[:,-1]),age==0)
    np.testing.assert_array_equal(np.isfinite(x[:,-2]) & ~np.isfinite(x[:,-1]),age==1)
    # Require four consecutive observations. In 2024–25 most ED series are one week late.
    z = np.where(age[:,None]==0,x[:,1:],x[:,:4])
    before = z[:,:2].mean(1)
    delta = z[:,2:].mean(1)-before
    floor = np.array([5.,.0005])[:,None]
    rise = np.isin(age,[0,1]) & (delta>=np.maximum(.1*before,floor))
    return np.where(rise,delta,np.nan)


def common(fixed,season,view):
    if DISEASE=='flu':
        return margins(fixed,tree_quantiles(season,view))['half_gaps']
    a,b = PAIRS[DISEASE][:2]
    fixed['half'] = (fixed[a]+fixed[b])/2
    fixed['half'][:,:,:,0] = np.floor(fixed['half'][:,:,:,0]+.5)
    q = fixed_margins(DISEASE,fixed)
    return q['half_admissions_neighbors_ed' if DISEASE=='rsv' else 'covid_admissions_half_ed']


def couple(banks,q,day,offset=0):
    # Shared transformations across all seeds. Never mix members independently by week.
    a,b = [np.argsort(v,axis=0,kind='stable') for v in banks[:2]]
    usual,changes = match_quantiles(a,q),match_quantiles(b,q)
    mix = np.concatenate([usual,changes])
    np.testing.assert_array_equal(np.quantile(mix,LEVELS,axis=0),q)
    _,trend = next(smooth_orders(b,{'trend':SMOOTH['trend']}))
    result = dict(usual=usual,changes=changes,equal_paths=mix,trend=match_quantiles(trend,q))
    if NOISE:
        for name,z in count_noise.perturb(usual,day,offset):
            np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=0),q)
            result[name] = z
    for name,bank in zip(EXTRA,banks[2:],strict=True):
        result[name] = match_quantiles(bank.argsort(axis=0,kind='stable'),q)
    if MOVEMENT:
        for name,z in count_noise.slope_shocks(changes,day,offset):
            np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=0),q)
            result[name] = z
    return result


def gap_margins(fixed,season,view,names):
    if GAPS=='release':
        from flu_release import forecasts
        f,models = forecasts(season,view,names[0].split('.')[0])
        for k in ('locations','targets','dates','mask','past','age'):
            np.testing.assert_array_equal(f[k],fixed[k])
        from holiday_levels import candidates
        models.update(candidates(f,models['current_ed'],season))
        from flu_january import signals, adjust
        reports = signals(f,season)
        for label,strength in [('january',.5),('january_full',1.)]:
            models[label] = adjust(models['holiday_split'],f,season,reports,
                                   lag=1,smooth=True,strength=strength)
        return {k:models[k] for k in RELEASE}
    from ed_trees import forecasts
    from gap_blend import combination
    trees = forecasts(season,view,fixed)
    ref = margins(fixed,tree_quantiles(season,view))
    # Use the ED-delay network for the ED quantiles and the network trained
    # with both kinds of gaps for admissions. Joint ranks still come from one model.
    def blend(both,ed):
        q = trees['mix'].copy()
        for c,name in enumerate((both,ed)):
            with np.load(STUDY/'paired'/name/f'flu-{season}-{view}.npz') as f:
                for key in ('dates','locations','targets'):
                    np.testing.assert_array_equal(f[key],fixed[key])
                q[:,:,:,c] = combination(fixed,ref,trees,f['q'])[:,:,:,c]
        return q
    if GAPS=='synchrony':
        return {k:blend(name.replace('.ed.','.both.'),name) for k,name in zip(LOSSES,names,strict=True)}
    return {'previous':trees['mix'],'new_weekly':blend(names[2],names[1])}


def gap_draws(banks,margins,i,sel,outage):
    result = {}
    if GAPS=='release':
        for j,keys in enumerate((RELEASE,['donor_paths'],['combined_paths'])):
            order = np.argsort(banks[j][i,sel],axis=0,kind='stable')
            _,ranks = next(smooth_orders(order,{'trend':SMOOTH['trend']}))
            for key in keys:
                result[key] = match_quantiles(ranks,margins[key if j==0 else 'current_ed'][:,i])
        # Pool complete draws across both targets and every state. No weekly adjustment.
        x = np.concatenate([banks[j][i,sel] for j in (1,3)])
        x[:,:,0] = np.floor(x[:,:,0]+.5)
        x[:,:,1] = x[:,:,1].clip(0,.25)
        result['native_pair'] = x
        # Select a whole bank before seeing outcomes. Never re-rank its draws.
        from trajectory import round_draws
        raw = banks[3 if outage else 0][i,sel].copy()
        result['native_switch'] = round_draws(raw[None],'flu')[0]
        return result
    if GAPS=='synchrony':
        for name,bank in zip(LOSSES,banks,strict=True):
            raw = bank[i,sel]
            native = raw.copy()
            native[:,:,0] = np.floor(native[:,:,0]+.5)
            native[:,:,1] = native[:,:,1].clip(0,.25)
            result[name+'_native'] = native
            order = np.argsort(raw,axis=0,kind='stable')
            _,ranks = next(smooth_orders(order,{'trend':SMOOTH['trend']}))
            result[name] = match_quantiles(ranks,margins[name][:,i])
            if name!='baseline':
                result[name+'_fixed'] = match_quantiles(ranks,margins['baseline'][:,i])
        return result
    for j,name in enumerate(METHODS[1:4]):
        order = np.argsort(banks[j][i,sel],axis=0,kind='stable')
        _,ranks = next(smooth_orders(order,{'trend':SMOOTH['trend']}))
        if j==0:
            result['previous'] = match_quantiles(ranks,margins['previous'][:,i])
        result[name] = match_quantiles(ranks,margins['new_weekly'][:,i])
        if name=='ed_paths' and GAPS=='gap-confirm':
            for label in ('wider_rises','christmas'):
                result[label] = match_quantiles(ranks,margins[label][:,i])
    if SLOPES:
        for name,z in zip(SLOPES,variants(result['ed_paths'],SLOPES.values()),strict=True):
            np.testing.assert_array_equal(np.quantile(z,LEVELS,axis=0),margins['new_weekly'][:,i])
            result[name] = z
    return result


def collect(season,view,rate):
    root = STRICT/'rv-s-r01' if DISEASE=='rsv' else STRICT
    with np.load(root/view/f'{DISEASE}-{season}.npz') as f:
        fixed = dict(f)
    assert fixed['locations'][-1]=='US'
    meta = json.loads((STUDY/'experiment.json').read_text())
    assert sha256(meta['dataset'])==meta['dataset_sha256']
    panel = for_hub(load(meta['dataset']),'flusight' if DISEASE=='flu' else DISEASE)
    past = prefix(panel,fixed)
    fixed['past'] = past
    jobs = {j['name']:j for j in read_jobs(STUDY)}
    names = templates(rate)
    weekly_q = gap_margins(fixed,season,view,names) if GAPS else dict(common=common(fixed,season,view))
    if GAPS=='gap-confirm':
        from christmas import adjustment, transform
        weekly_q['wider_rises'] = wider_rises(weekly_q['new_weekly'],past)
        weekly_q['christmas'] = transform(weekly_q['new_weekly'],adjustment(fixed['dates'],season))
    if MOVEMENT:
        forecasts = {}
        respiratory_blends('covid',view,fixed,forecasts,season)
        weekly_q['staged'] = forecasts['covid_admissions_staged_ed']
        weekly_q.update((k,forecasts['scaled_'+k]) for k in SCALED)
        weekly_q.update((k,forecasts[k]) for k in ('lag_scale','lag_mix'))
        del forecasts
    seeds = jobs[names[0]]['seeds']
    assert all(seeds==jobs[k]['seeds'] for k in names) and len(seeds)==8
    banks = [draw_bank(files(jobs[k],season,view,STUDY),fixed,view,continuous=True) for k in names]
    ids = np.random.default_rng(968).choice(4096,128,replace=False)
    examples = {k:[] for k in METHODS}
    pooled_q = {'native_pair':[],'native_switch':[]}
    if GAPS=='release':
        from refit import flu_outage
        outage = flu_outage(fixed)
    rows,seed_rows,lag,spatial,counts = [],[],[],[],[]
    if MOVEMENT:
        from spatial_paths import score as spatial_score
    for i,day in enumerate(fixed['dates'][:,0]):
        def paths(sel):
            if GAPS:
                return gap_draws(banks,weekly_q,i,sel,outage[i] if GAPS=='release' else False)
            q = weekly_q['staged' if MOVEMENT else 'common'][:,i]
            result = couple([b[i,sel] for b in banks],q,day,sel.start or 0)
            if MOVEMENT:
                # Repeat the same 4096-member trajectory template with the earlier ED blend.
                order = banks[1][i,sel].argsort(axis=0,kind='stable')
                result['changes_half'] = match_quantiles(order,weekly_q['common'][:,i])
                np.testing.assert_array_equal(result['changes_half'][:,:,0],result['changes'][:,:,0])
                # Secondary comparison on the same two path banks. Change admission
                # quantiles only, sharing each template member and innovation across arms.
                order0 = banks[0][i,sel].argsort(axis=0,kind='stable')
                for k in SCALED:
                    z = match_quantiles(order,weekly_q[k][:,i])
                    usual = match_quantiles(order0,weekly_q[k][:,i])
                    result[k+'_changes'] = z
                    result[k+'_random_trend'] = dict(count_noise.perturb(usual,day,sel.start or 0))['random_trend']
                    result[k+'_shared_slope'] = dict(count_noise.slope_shocks(z,day,sel.start or 0))['shared_slope']
                    for m in ('changes','random_trend','shared_slope'):
                        np.testing.assert_array_equal(result[k+'_'+m][:,:,1],result[m][:,:,1])
                for k in ('lag_scale','lag_mix'):
                    result[k] = match_quantiles(order,weekly_q[k][:,i])
                    np.testing.assert_array_equal(result[k][:,:,0],result['quarter_changes'][:,:,0])
            return result

        # Repeat the direction assessment seed by seed within each weekly forecast.
        # Sorting within each seed here keeps changes in spread between fits out of this check.
        eligible = np.isfinite(past[i]) & fixed['mask'][i].all(0) & (fixed['locations']!='US')
        if eligible.any():
            for j,seed in enumerate(seeds):
                sel = slice(512*j,512*(j+1))
                individual = paths(sel)
                for method,z in individual.items():
                    for c,target in enumerate(fixed['targets']):
                        keep = eligible[c]
                        if not keep.any():
                            continue
                        x = z[:,:,c].transpose(2,0,1)[keep]
                        y = fixed['truth'][i,:,c].T[keep]
                        stat = direction(x,y,past[i,c,keep],c==0)
                        seed_rows.append(dict(seed=seed,model=method,target=target,n=len(y),ref=day,
                                              direction_rps=stat['direction_rps'].mean()))
        for method,z in paths(slice(None)).items():
            if method in pooled_q:
                from refit import sampled_quantiles
                pooled_q[method].append(sampled_quantiles(z[None]))
            keep = np.r_[ids[:64],4096+ids[:64]] if method in ('equal_paths','native_pair') else ids
            examples[method].append(z[keep])
            lag.extend(peak_lag.scores(z,fixed,i,past[i],method))
            counts.extend(synchrony.evaluate(z,fixed,i,past[i],method))
            if MOVEMENT:
                ok = fixed['mask'][i,:,:,:-1].all((0,2))
                if ok.any():
                    for stat in spatial_score(z[...,:-1],fixed['truth'][i,:,:,:-1],ok):
                        spatial.append(dict(ref=day,model=method,**stat))
            for c,target in enumerate(fixed['targets']):
                take = fixed['mask'][i,:,c].all(0)
                if not take.any():
                    continue
                y = fixed['truth'][i,:,c].T[take]
                x = z[:,:,c].transpose(2,0,1)[take]
                v = past[i,c,take]
                result = metrics(x,y,c==0)
                if NOISE:
                    result = result.assign(**count_noise.movement(x,y,c==0))
                rise = np.isfinite(v)
                if rise.any():
                    for key,values in direction(x[rise],y[rise],v[rise],c==0).items():
                        result.loc[rise,key] = values.astype(float)
                rows.append(result.assign(target=target,model=method,ref=day,location=fixed['locations'][take],
                                          age=fixed['age'][i,c,take],admission_age=fixed['age'][i,0,take],rising=rise))
    folder = ROOT/f'{season}-{view}-{rate}'
    folder.mkdir(parents=True,exist_ok=True)
    if GAPS=='release':
        weekly_q.update({k:np.concatenate(v,axis=1) for k,v in pooled_q.items()})
    np.savez_compressed(folder/'examples.npz',**{k:np.stack(v) for k,v in examples.items()},
                        seeds=seeds,templates=names,member=ids,
                        **(dict(native_pair_member=np.r_[ids[:64],4096+ids[:64]],
                                native_switch_source=np.where(outage,names[3],names[0])) if GAPS=='release' else {}),
                        **({} if GAPS else dict(equal_paths_member=np.r_[ids[:64],4096+ids[:64]])),
                        **{k:fixed[k] for k in ['dates','targets','locations','mask','truth','age']},past=past)
    weekly_rows,issues = [],[]
    for k,q in weekly_q.items():
        info = dict(model=k)
        if GAPS=='release':
            info['season'] = season
        r,w = weekly(q,fixed,info,holiday=GAPS=='release')
        weekly_rows.extend(r)
        issues.extend(w)
    if GAPS=='release':
        pd.concat(issues).to_csv(folder/'issues.csv',index=False)
    pd.DataFrame(weekly_rows).to_csv(folder/'weekly.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(folder/'seed.csv',index=False)
    pd.concat(lag).to_csv(folder/'lag.csv.gz',index=False)
    pd.DataFrame(counts).to_csv(folder/'synchrony.csv',index=False)
    if MOVEMENT:
        pd.DataFrame(spatial).to_csv(folder/'spatial.csv',index=False)
    pd.concat(rows).to_csv(folder/'tmp.csv.gz',index=False)
    (folder/'tmp.csv.gz').replace(folder/'paths.csv.gz')


def rank():
    summaries,uncertainty,weekly_rows,seed_rows = [],[],[],[]
    pairs = [('changes','usual'),('trend','changes'),('trend','usual'),
             ('equal_paths','changes'),('equal_paths','usual')]
    pairs.extend((k,b) for k in NOISE for b in ('usual','changes'))
    pairs.extend((k,b) for k in EXTRA for b in ('usual','changes','random_trend','noise') if k!=b)
    if MOVEMENT:
        pairs.extend((k,b) for k in count_noise.DRIFTS for b in ('changes','random_trend','move'))
        pairs.extend([('shared_slope','separate_slope'),('changes','changes_half')])
        pairs.extend((k,'quarter_changes') for k in ('lag_scale','lag_mix'))
        for m in ('changes','random_trend','shared_slope'):
            pairs.extend([(k+'_'+m,m) for k in SCALED])
            pairs.append(('quarter_'+m,'equal_'+m))
    if GAPS=='release':
        pairs = [(k,'prior') for k in METHODS if k!='prior']
        pairs.extend((k,'current_ed') for k in METHODS if k not in ('current_ed','prior'))
        pairs.append(('split_wide','prior_wide'))
        pairs.extend((k,'lift20') for k in ('holiday_levels','holiday_split'))
        pairs.extend((k,'holiday_split') for k in ('january','january_full'))
        pairs.append(('native_switch','native_pair'))
    elif GAPS=='synchrony':
        pairs = [(k,'baseline') for k in METHODS if k!='baseline' and not k.endswith('_native')]
        pairs += [(k+'_native','baseline_native') for k in LOSSES[1:]]
        pairs += [('mixed','local'),('mixed','collective'),('mixed','mixed_fixed')]
    elif GAPS:
        pairs = [(k,b) for k in METHODS[1:] for b in METHODS[:2] if k!=b]+[('both_paths','ed_paths')]
        pairs.extend((k,'ed_paths') for k in SLOPES)
        if GAPS=='gap-confirm':
            pairs.extend((k,'ed_paths') for k in ('wider_rises','christmas'))
    for s,v,r in CASES:
        folder = ROOT/f'{s}-{v}-{r}'
        info = dict(season=s,inputs=v,rate=r)
        weekly_rows.append(pd.read_csv(folder/'weekly.csv').assign(**info))
        d = pd.read_csv(folder/'paths.csv.gz')
        seed = pd.read_csv(folder/'seed.csv')
        seed['total'] = seed.direction_rps*seed.n
        totals = seed.groupby(['target','model','seed'])[['n','total']].sum()
        check = d[d.rising & (d.location!='US')].groupby(['target','model']).size()
        assert totals.n.eq(check.reindex(totals.index.droplevel('seed')).to_numpy()).all()
        assert totals.groupby(['target','model']).size().eq(8).all()
        seed_rows.append(totals.assign(direction_rps=totals.total/totals.n,**info).reset_index())
        grouped = d.groupby(['ref','target','location'])
        assert grouped.size().eq(len(METHODS)).all() and grouped.model.nunique().eq(len(METHODS)).all()
        assert grouped.rising.nunique().eq(1).all() and d.direction_rps.notna().eq(d.rising).all()
        assert grouped[['decline_actual','continue_actual']].nunique().le(1).all().all()
        for event in ('decline','continue'):
            assert d[event+'_actual'].notna().eq(d.rising).all()
        for (target,area),g in d.groupby(['target',np.where(d.location=='US','US','states')]):
            groups = dict(all=g.age.notna(),rising=g.rising,current=g.rising&(g.age==0),
                          delayed=g.rising&(g.age==1))
            if NOISE:
                groups.update(current_admissions=g.admission_age==0,rising_current=g.rising&(g.admission_age==0))
            for name,take in groups.items():
                if not take.any():
                    continue
                data = g[take]
                meta = dict(**info,target=target,area=area,group=name)
                by = data.groupby('model')
                stat = by.mean(numeric_only=True).assign(n=by.size(),weeks=by.ref.nunique(),**meta)
                if name in ('all','current_admissions'):
                    # Direction is defined only for a reported rise.
                    stat.loc[:,['direction_rps','decline_prob','decline_actual','continue_prob',
                                'continue_actual','change_wis']] = np.nan
                summaries.append(stat.reset_index())
                if area!='states' or name not in ('all','rising','current_admissions','rising_current'):
                    continue
                by = data.groupby(['ref','model'])
                issues = by.mean(numeric_only=True).assign(n=by.size())
                dates = pd.date_range(data.ref.min(),data.ref.max(),freq='7D').strftime('%Y-%m-%d')
                idx = pd.MultiIndex.from_product([dates,METHODS],names=['ref','model'])
                padded = issues.reindex(idx,fill_value=0).reset_index()
                metrics_ = ['peak_week_rps','peak_wis','large_brier','reversal_brier','total_wis']
                if NOISE:
                    metrics_.append('movement_wis')
                if name in ('rising','rising_current'):
                    metrics_ += ['direction_rps','change_wis']
                for metric in metrics_:
                    if issues[metric].notna().all():
                        for row in compare(padded,pairs,metric,**meta):
                            uncertainty.append(dict(row,issues=data.ref.nunique()))
    completed = [(dict(season=s,inputs=v,rate=r),ROOT/f'{s}-{v}-{r}'/'lag.csv.gz') for s,v,r in CASES]
    if all(path.exists() for _,path in completed):
        peak_lag.summarize(((info,pd.read_csv(path,parse_dates=['ref'])) for info,path in completed),STUDY.name,SLOPES)
    if all(path.with_name('synchrony.csv').exists() for _,path in completed):
        frames = (pd.read_csv(path.with_name('synchrony.csv')).assign(**info) for info,path in completed)
        counts = synchrony.summarize(frames,STUDY.name)
        if GAPS and GAPS!='release':
            synchrony.plot(counts,STUDY.name,'baseline' if GAPS=='synchrony' else 'ed_paths')
    if GAPS=='release':
        from flu_release import native_scores
        from holiday_levels import confirmation
        confirmation(ROOT,CASES)
        native_scores(pd.concat(pd.read_csv(path.with_name('issues.csv')).assign(**info) for info,path in completed))
    d = pd.concat(summaries)
    dest = OUT/(STUDY.name+'-rises')
    d.to_csv(str(dest)+'.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(str(dest)+'-uncertainty.csv',index=False)
    pd.concat(weekly_rows).to_csv(str(dest)+'-weekly.csv',index=False)
    pd.concat(seed_rows).to_csv(str(dest)+'-seeds.csv',index=False)
    if MOVEMENT:
        spatial = pd.concat(pd.read_csv(ROOT/f'{s}-{v}-{r}'/'spatial.csv').assign(
            season=s,inputs=v,rate=r) for s,v,r in CASES)
        keys = ['season','inputs','rate','outcome']
        by = spatial.groupby(keys+['ref'])
        assert by.model.nunique().eq(len(METHODS)).all() and by.actual.nunique().eq(1).all()
        grouped = spatial.groupby(keys+['model'])
        grouped.mean(numeric_only=True).assign(n=grouped.size()).to_csv(OUT/f'{STUDY.name}-spatial.csv')
    print(d.query("group=='rising' and area=='states' and inputs=='archived' and rate=='base'").pivot(
        index=['season','target','n'],columns='model',values='direction_rps').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
    else:
        names = {j['name'] for j in read_jobs(STUDY)}
        assert all(set(templates(r))<=names for _,_,r in CASES)
        todo = [i for i,(s,v,r) in enumerate(CASES) if not (ROOT/f'{s}-{v}-{r}'/'paths.csv.gz').exists()]
        print(len(CASES),'paired path comparisons,',len(todo),'remaining')
        print(','.join(map(str,todo)))

"""Evaluate intact four-week draws against two rearrangements with identical weekly forecasts."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from chromantis.experiment.planner import read_jobs, replay_folder, seed_state
from fall import LEVELS, OUT, loss
from seasons import CACHE, PROBLEM, sources
from strict import replay_path

ROOT = Path('data/experiments')/(sys.argv[2] if __name__=='__main__' else 'rp16-flu')
DEST = ROOT/'trajectories'
DISEASE = ROOT.name.split('-')[1]
WINTER = ROOT.name.startswith('rp16-flu-winter-')
SCORE_DRAWS = WINTER or ROOT.name in ('rp16-flu-gap-confirm','rp16-flu-synchrony','rp16-flu-pulse','rp16-flu-release','rp16-rsv-delays','rp16-rsv-levels','rp16-rsv-pulse',
                             'rp16-covid-movement','rp16-covid-amplitude','rp16-covid-pulse','rp16-covid-anchor')
PULSE = WINTER or ROOT.name in ('rp16-flu-pulse','rp16-covid-pulse','rp16-rsv-pulse')
COVID_TEMPLATES = [f'growth.{rate}.paths.changes.none.{arm}' for rate in ('base','slow')
                   for arm in ('baseline','relative')]


def files(job, season, view, root=ROOT):
    if job is None:
        paths = sources('holidays',season)
        if view=='archived':
            paths = [replay_path(p.parents[2])/p.relative_to(p.parents[2]) for p in paths]
        return paths
    paths = []
    for seed in job['seeds']:
        attempt, _, done = seed_state(root,job['scenario'],seed)
        assert done, (job['name'],seed)
        if view=='archived':
            attempt = replay_folder(root,attempt,view)
            assert (attempt/'manifest.json').is_file()
        paths.append(attempt/f'eval_{season}'/'corrected'/'forecasts.npz')
    return paths


def covid_samples(fold, saved, view):
    """The first COVID sweep retained quantiles. Regenerate only its corrected growth draws on CPU."""
    from dataclasses import replace
    import json
    import pickle
    import torch
    from chromantis.experiment import fit

    meta = json.loads((fold/'manifest.json').read_text())
    assert fit.sha256(meta['dataset']) == meta['dataset_sha256']
    scenario = replace(fit.Scenario.from_string(meta['scenario']), save_samples=True)
    assert scenario.decoder=='growth' and scenario.reconstruction_labels
    problem = replace(fit.Problem.load(meta['problem']), evaluation_inputs=view)
    model = fit.load_model(torch.load(fold/'model.pt',map_location='cpu',weights_only=False))
    model = fit.ForecastSlice(model,problem.future_indices(scenario))
    with (fold/'nowcaster.pkl').open('rb') as f:
        corrector = pickle.load(f)

    def prepare(eps):
        return corrector.apply_batch(fit.forecast_labels(problem,scenario,eps))

    with TemporaryDirectory() as directory:
        fit.training.evaluate_hubs(model,fit.load(meta['dataset']),problem,scenario,
            meta['held_out_season'],meta['seed'],meta['eval_members'],'cpu',Path(directory),prepare=prepare)
        with np.load(Path(directory)/'forecasts.npz') as f:
            for key in ['target_dates','locations','target_names','truth','mask','forecast_cutoff_utc_covid',
                        'available_covid','filled_covid']:
                np.testing.assert_array_equal(f[key],saved[key])
            # Archived draws also used CPU. Original gap-filled forecasts used CUDA's different RNG.
            if view=='archived':
                # Different CPU kernels can disagree by several counts when a tail
                # exceeds a million. Keep the integer rounding allowance for low counts.
                q, prior = f['quantiles'],saved['quantiles']
                np.testing.assert_allclose(q[:,:,:,0],prior[:,:,:,0],atol=1,rtol=1e-4)
                np.testing.assert_allclose(q[:,:,:,1],prior[:,:,:,1],atol=1e-5,rtol=1e-4)
                print('Max differences by target',meta['seed'],np.abs(q-prior).max((0,1,2,4)),flush=True)
            return f['samples']


def draw_bank(paths, fixed, view, *, continuous=False, originals=None):
    assert len(set(paths))==len(paths)==8
    dates = fixed['dates']
    pieces = []
    disease = fixed['targets'][0].split('_')[1]
    hub = 'flusight' if disease=='flu' else disease
    for j,p in enumerate(paths):
        with np.load(p) as f:
            days = f['target_dates'].astype('datetime64[D]')
            ix = np.searchsorted(days[:,0],dates[:,0])
            np.testing.assert_array_equal(days[ix],dates)
            np.testing.assert_array_equal(f['locations'],fixed['locations'])
            np.testing.assert_array_equal(f['target_names'],fixed['targets'])
            use = fixed['mask']
            assert f['mask'][ix][use].all()
            np.testing.assert_allclose(f['truth'][ix][use],fixed['truth'][use])
            if view=='archived':
                assert not f['filled_'+hub].any()
            if originals is None:
                x = f['samples'][ix]
            else:
                x = covid_samples(originals[j].parents[1],f,view)[ix]
            assert x.shape==(len(dates),512,dates.shape[1],2,len(fixed['locations']))
            pieces.append(x)
    draws = np.concatenate(pieces,axis=1)
    assert np.isfinite(draws).all()
    if continuous:
        return draws
    return round_draws(draws,disease)


def round_draws(draws,disease):
    draws[:,:,:,0] = np.floor(draws[:,:,:,0].clip(min=0)+.5)
    draws[:,:,:,1] = draws[:,:,:,1].clip(0,.25 if disease=='flu' else 1.)
    return draws


def rearrange(draws, rng):
    # Shuffle entire weekly vectors together, preserving each week's spatial and cross-target dependence.
    yield 'intact',draws
    order = np.stack([rng.permutation(len(draws)) for _ in range(4)],axis=1)
    yield 'shuffle',draws[order,np.arange(4)]
    # This extreme imposes a common percentile across weeks within each location and target.
    yield 'equal_rank',np.sort(draws,axis=0)


def reversals(z,count):
    """Flag any turn and a stricter event with both successive steps large."""
    d = np.diff(z,axis=-1)
    turn = d[...,1:]*d[...,:-1]<0
    # At least 10% of the window mean, with a floor of five admissions
    # or 0.05 percentage points of ED visits. Apply the same rule per draw.
    minimum = np.maximum(5. if count else .0005, .1*z.mean(-1))
    large = abs(d)>=minimum[...,None]
    return turn.any(-1),(turn & large[...,1:] & large[...,:-1]).any(-1)


def direction(x,y,past,count):
    # x is [state, member, week]. Compare weeks 2–3 with weeks 0–1.
    change = lambda z: z[...,2:].mean(-1)-z[...,:2].mean(-1)
    future,actual = change(x),change(y)
    decline = (future<0).mean(1)
    continued = (future>=past[:,None]).mean(1)
    down,up = actual<0,actual>=past
    # Ranked probability score for decline, slower or flat, and continued growth.
    rps = (decline-down)**2+(continued-up)**2
    scale = 1 if count else 100
    return dict(direction_rps=rps,decline_prob=decline,decline_actual=down,
                continue_prob=continued,continue_actual=up,
                change_wis=scale*loss(np.quantile(future,LEVELS,axis=1).T,actual))


def metrics(x,y,count):
    """x[task, draw, week], y[task, week]. Earliest maximum breaks ties."""
    def wis(v,truth):
        q = np.quantile(v,LEVELS,axis=1).T
        return loss(q,truth)
    when, day = x.argmax(2), y.argmax(1)
    weeks = y.shape[-1]
    assert weeks==x.shape[-1] and weeks in (4,12)
    rps = sum(((when<=h).mean(1)-(day<=h))**2 for h in range(weeks-1))
    def interior(a):
        return a[...,1:-1].max(-1)>np.maximum(a[...,0],a[...,-1])
    def late(a):
        return a[...,weeks//2:].max(-1)>a[...,:weeks//2].max(-1)
    turns,large = reversals(x,count)
    seen,big = reversals(y,count)
    reversal,major = turns.mean(1),large.mean(1)
    crest = interior(x).mean(1)
    up = late(x).mean(1)
    scale = 1 if count else 100
    p,t = x.max(2),y.max(1)
    out = dict(peak_week_rps=rps,peak_wis=scale*wis(p,t),
               reversal_brier=(reversal-seen)**2,reversal_prob=reversal,reversal_actual=seen,
               large_brier=(major-big)**2,large_prob=major,large_actual=big,
               interior_brier=(crest-interior(y))**2,interior_prob=crest,interior_actual=interior(y),
               later_brier=(up-late(y))**2,later_prob=up,later_actual=late(y))
    if count:
        out.update(peak_logwis=wis(np.log1p(p),np.log1p(t)),total_wis=wis(x.sum(2),y.sum(1)),
                   total_logwis=wis(np.log1p(x.sum(2)),np.log1p(y.sum(1))))
    if weeks==12:
        def change(a):
            first,last = a[...,:4].mean(-1),a[...,8:].mean(-1)
            return last-first,(first-last)>=np.maximum(.4*first,5. if count else .0005)
        delta,drop = change(x)
        actual,seen = change(y)
        out.update(long_change_wis=scale*wis(delta,actual),drop_prob=drop.mean(1),drop_actual=seen,
                   drop_brier=(drop.mean(1)-seen)**2)
    return pd.DataFrame(out)


def collect(name,job):
    blocks = []
    pulse = []
    links = []
    link = False
    if ROOT.name=='rp16-covid-amplitude':
        import covid_link
        link = name in covid_link.TEMPLATES
    rows,issues = [],[]
    DEST.mkdir(exist_ok=True)
    for season in PROBLEM.folds:
        with np.load(CACHE/f'{DISEASE}-{season}.npz') as f:
            fixed = dict((k,f[k]) for k in ['dates','mask','truth','targets','locations'])
        dates,locs = fixed['dates'],fixed['locations']
        for view in ['reported','archived']:
            originals = files(job,season,'reported') if ROOT.name=='rp16-covid-paths' else None
            paths = files(job,season,view)
            blend = ROOT.name=='rp16-rsv-delays' and name.endswith('.original')
            winter = ROOT.name=='rp16-covid-pulse' and name in COVID_TEMPLATES and view=='archived'
            draws = draw_bank(paths,fixed,view,originals=originals,continuous=blend or link or winter)
            if winter:
                from rsv_holiday import compare as holiday_check
                from shortlist import candidates,FRESH
                f,m = candidates('covid',season,view,FRESH['covid'])
                for key in ('dates','mask','locations','targets'):
                    np.testing.assert_array_equal(fixed[key],f[key])
                folder = DEST/name/season
                folder.mkdir(exist_ok=True,parents=True)
                holiday_check(f,m['scaled_quarter'],draws,season,name.split('.')[1],folder,True)
                round_draws(draws,DISEASE)
            if link:
                links.extend(covid_link.confirmation(name,season,view,draws,fixed))
                round_draws(draws,DISEASE)
            if blend:
                import rsv_mix
                assert name in rsv_mix.NAMES
                rsv_mix.collect(name,season,view,paths,draws,job['seeds'])
                round_draws(draws,DISEASE)
            if SCORE_DRAWS:
                from strict import archived_rises, reference
                from refit import sampled_quantiles,weekly
                with np.load(reference(DISEASE,season,view)) as f:
                    for key in ('dates','mask','locations','targets'):
                        np.testing.assert_array_equal(fixed[key],f[key])
                    np.testing.assert_array_equal(fixed['truth'][fixed['mask']],f['truth'][f['mask']])
                    fixed['age'] = f['age']
                fixed['past'] = archived_rises(DISEASE,season,fixed)
                q = sampled_quantiles(draws)
                info = dict(model=name,season=season,inputs=view)
                holiday = PULSE
                r,w = weekly(q,fixed,info,holiday)
                rows.extend(r)
                issues.extend(w)
                if holiday:
                    import christmas
                    if WINTER:
                        import flu_winter
                        flu_winter.collect(DEST,draws,fixed,info,job['seeds'])
                    stats,updated = christmas.pulse(draws,fixed,info)
                    pulse.append(stats)
                    if updated is not None:
                        ix,q_new,changed = updated
                        q[:,ix] = q_new
                        r,w = weekly(q,fixed,changed,holiday)
                        rows.extend(r)
                        issues.extend(w)
            if DISEASE in ('covid','rsv'):
                member = np.random.default_rng(968).choice(draws.shape[1],128,replace=False)
                np.savez_compressed(DEST/f'{name}-{season}-{view}.npz',samples=draws[:,member],
                                    member=member,seeds=job['seeds'],**fixed)
            rng = np.random.default_rng(806)
            for i,day in enumerate(dates[:,0]):
                for kind,z in rearrange(draws[i],rng):
                    for c,target in enumerate(fixed['targets']):
                        take = fixed['mask'][i,:,c].all(0) & (locs!='US')
                        if not take.any():
                            continue
                        y = fixed['truth'][i,:,c].T[take]
                        x = z[:,:,c].transpose(2,0,1)[take]
                        result = metrics(x,y,c==0)
                        if ROOT.name=='rp16-rsv-levels' and kind=='intact':
                            past = fixed['past'][i,c,take]
                            rising = np.isfinite(past)
                            if rising.any():
                                for key,v in direction(x[rising],y[rising],past[rising],c==0).items():
                                    result.loc[rising,key] = v.astype(float)
                        blocks.append(result.assign(name=name,season=season,inputs=view,kind=kind,
                            ref=day,location=locs[take],target=target))
            if ROOT.name=='rp16-covid-anchor' and view=='archived':
                import covid_anchor
                covid_anchor.collect(ROOT,job,season,fixed,draws)
            del draws
            print(name,season,view,flush=True)
    d = pd.concat(blocks,ignore_index=True)
    if pulse:
        pd.concat(pulse).to_csv(DEST/f'{name}-pulse.csv',index=False)
    if link:
        pd.DataFrame(links).to_csv(DEST/f'{name}-link.csv',index=False)
    if SCORE_DRAWS:
        pd.DataFrame(rows).to_csv(DEST/f'{name}-weekly.csv',index=False)
        pd.concat(issues).to_csv(DEST/f'{name}-issues.csv',index=False)
    temp = DEST/f'{name}.partial.csv.gz'
    d.to_csv(temp,index=False)
    temp.replace(DEST/f'{name}.csv.gz')


def rank(names):
    keys = ['season','inputs','target','kind','ref','location']
    frames = []
    for name in names:
        df = pd.read_csv(DEST/f'{name}.csv.gz')
        support = df.set_index(keys,verify_integrity=True).index
        if frames:
            assert support.equals(reference)
        else:
            reference = support
        frames.append(df)
    d = pd.concat(frames,ignore_index=True)
    stat = d.groupby(['name',*keys[:4]]).mean(numeric_only=True)
    stat['n'] = d.groupby(['name',*keys[:4]]).size()
    stat.to_csv(OUT/f"{ROOT.name.removeprefix('rp16-')}-trajectories.csv")
    if ROOT.name=='rp16-covid-amplitude':
        import covid_link
        covid_link.rank(DEST)
    if ROOT.name=='rp16-covid-anchor':
        import covid_anchor
        covid_anchor.rank(DEST,names,PROBLEM.folds)
    if ROOT.name=='rp16-covid-pulse':
        for key in ('weeks','paths'):
            frames = [pd.read_csv(DEST/name/s/f'holiday-{key}.csv').assign(network=name)
                      for name in COVID_TEMPLATES for s in PROBLEM.folds]
            pd.concat(frames).to_csv(OUT/f'covid-holiday-confirm-{key}.csv',index=False)
    if SCORE_DRAWS:
        models = set(names)
        if PULSE:
            models.update(m.removesuffix('baseline')+'posthoc' for m in names if m.endswith('.baseline'))
            pulse = pd.concat(pd.read_csv(DEST/f'{m}-pulse.csv') for m in names)
            assert pulse.groupby(['season','inputs','target','area','ref']).model.nunique().eq(len(models)).all()
            prefix = ROOT.name.removeprefix('rp16-') if WINTER else f'{DISEASE}-pulse'
            pulse.to_csv(OUT/f'{prefix}-paths.csv',index=False)
        for label in ('weekly','issues'):
            scores = pd.concat(pd.read_csv(DEST/f'{m}-{label}.csv') for m in names)
            cells = ['target','season','inputs','group' if label=='weekly' else 'ref']
            by = scores.groupby(cells)
            assert by.n.nunique().eq(1).all() and by.model.nunique().eq(len(models)).all()
            scores.to_csv(OUT/f'{ROOT.name}-draws-{label}.csv',index=False)
    if WINTER:
        import flu_winter
        flu_winter.rank(DEST,names,PROBLEM.folds)
    if ROOT.name=='rp16-rsv-levels':
        from factorial import design, uncertainty
        _,pairs = design('rsv-levels')
        native = pd.read_csv(OUT/f'{ROOT.name}-draws-issues.csv').rename(columns={'model':'name'})
        for metric in ('wis','logwis'):
            native[metric+'_sum'] = native[metric]*native.n
        uncertainty(native,pairs,rsv_context=True).to_csv(OUT/f'{ROOT.name}-draws-effects.csv',index=False)
    if ROOT.name in ('rp16-rsv-context','rp16-rsv-delays','rp16-rsv-levels'):
        import json
        from chromantis.dataset.build import load, for_hub
        from chromantis.experiment.provenance import sha256
        from factorial import rsv_paths
        meta = json.loads((ROOT/'experiment.json').read_text())
        assert sha256(meta['dataset'])==meta['dataset_sha256']
        stats = rsv_paths(d,for_hub(load(meta['dataset']),'rsv'),ROOT.name.removeprefix('rp16-'))
        stats.to_csv(OUT/f'{ROOT.name}-path-effects.csv',index=False)
        if ROOT.name=='rp16-rsv-delays':
            import rsv_mix
            rsv_mix.rank()
    print(stat.xs(('archived',f'nhsn_{DISEASE}_admissions','intact'),level=('inputs','target','kind')).round(5).to_string())


if __name__=='__main__':
    jobs = {'existing-holidays':None} if ROOT.name=='rp16-flu' else {}
    jobs.update({j['name']:j for j in read_jobs(ROOT) if not j['name'].startswith('quantile.')})
    if sys.argv[1]=='collect':
        name = list(jobs)[int(sys.argv[3])]
        # A continuation waits for the original array. Some members may finish while it waits.
        if not (DEST/f'{name}.csv.gz').is_file():
            collect(name,jobs[name])
    elif sys.argv[1]=='rank':
        rank(jobs)
        from outage_switch import STUDIES, summarize
        if ROOT.name in STUDIES:
            summarize(ROOT.name,paths=True)
    else:
        todo = [i for i,k in enumerate(jobs) if not (DEST/f'{k}.csv.gz').is_file()]
        print(len(jobs),'forecast ensembles,',len(todo),'remaining')
        print(','.join(map(str,todo)))

"""Use only the last pre-interruption forecast. Never update draws or their weights during a gap."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.experiment import fit
from chromantis.experiment.planner import read_jobs
from fall import LEVELS, OUT, scores
from frozen_reports import LAGS, bank, continue_paths, subset, windows
from issue_uncertainty import compare
from refit import path_scores, weekly
from seasons import mixture, read_model
from strict import DEST as FIXED
from trajectory import draw_bank, files

ROOT = Path('data/experiments/rp16-covid-extended')
SHORT = ROOT.parent/'rp16-covid-turns'
DEST = ROOT/'interruptions'
MODES = ['block','repeat','weekly','four','joint','twelve']
PREFIX = [f'growth.{rate}.paths.{label}' for rate in ('base','slow') for label in ('usual','changes')]
STEM = 'covid-extended'
SEED = 488
FORWARD = os.getenv('LONG_FORWARD')=='1'
BALANCE = os.getenv('LONG_BALANCE')=='1'
LONG = BALANCE or FORWARD or os.getenv('LONG_CHANGES')=='1'
if LONG:
    STEM = 'covid-long-changes'
    ROOT = ROOT.with_name('rp16-'+STEM)
    SHORT = ROOT.parent/'rp16-covid-amplitude'
    DEST = ROOT/'interruptions'
    PREFIX = [p for p in PREFIX if p.endswith('.changes')]
    MODES = ['block','block-scaled']+[f'{size}-{w}' for size in ('none','joint') for w in (0,.5,2,8)]
    SEED = 536
if FORWARD:
    STEM = 'covid-forward'
    ROOT = SHORT = ROOT.with_name('rp16-'+STEM)
    DEST = ROOT/'interruptions'
    MODES = ['none-0','joint-0','admissions-0','ed-0','independent-0','none-weekly','joint-weekly']
    SEED = 616
if BALANCE:
    assert not FORWARD
    STEM = 'covid-balance'
    ROOT = SHORT = ROOT.with_name('rp16-'+STEM)
    DEST = ROOT/'interruptions'
    MODES = [f'{size}-{share}' for size in ('none','joint','symmetric_joint') for share in (20,50)]
    SEED = 648
CASES = [(s,p,m) for s in ('2024-2025','2025-2026') for p in PREFIX for m in MODES]
KEYS = ['season','prefix','view','delay','target']


def twelve(fixed):
    # The same revised outcome appears in several overlapping four-week windows.
    # Extend only to days with held-out truth in the reference comparison.
    dates = fixed['dates'][:,:1]+7*np.arange(12)
    assert (np.diff(dates[:,0]).astype(int)==7).all()
    result = dict(fixed,dates=dates)
    for key in ('truth','mask'):
        a = fixed[key]
        out = np.zeros((*dates.shape,*a.shape[2:]),dtype=a.dtype)
        out[:,:4] = a
        for j in range(1,9):
            out[:-j,j+3] = a[j:,3]
        result[key] = out
    return result


def source(prefix,mode):
    if not FORWARD and not BALANCE and mode in MODES[:2]:
        suffix = ('.none' if mode=='block' else '.joint') if LONG else ''
        return SHORT,prefix+suffix
    return ROOT,prefix+'.'+mode


def predictions(season,prefix,mode,view,short,long):
    root,name = source(prefix,mode)
    extend = not FORWARD and not BALANCE and root==SHORT
    job = next(j for j in read_jobs(root) if j['name']==name)
    assert job['seeds']==list(range(SEED,SEED+8))
    paths = files(job,season,view,root)
    if FORWARD and view=='archived':
        y = int(season[:4])
        for file in files(job,season,'reported',root):
            manifest = json.loads((file.parents[1]/'manifest.json').read_text())
            assert manifest['fold']['training_seasons']==[f'{i}-{i+1}' for i in (y-2,y-1)]
            assert manifest['held_out_season']==season
    data = short if extend else long
    x = draw_bank(paths,data,view,continuous=True)
    q, members = read_model(paths,data['dates'][:,0],data['locations'],data['targets'],
                            return_members=True,weeks=data['dates'].shape[1])
    if mode=='repeat':
        ix = np.minimum(np.arange(12),3)
        x,q,members = x[:,:,ix],q[:,:,ix],members[:,:,:,ix]
    elif extend:
        p = fit.Problem.load(root/'problem.json')
        meta = json.loads((root/'experiment.json').read_text())
        assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
        panel = fit.load(meta['dataset'])
        np.testing.assert_array_equal(panel['locations'],data['locations'])
        ratios = bank(panel,p,season,steps=8)
        x = continue_paths(x,ratios.astype(x.dtype))
        # Compute one issue at a time. Use the original four weeks of quantiles verbatim.
        tail = []
        for issue in x:
            seq = issue[:,4:].reshape(8,512,8,2,52)
            tail.append(np.quantile(seq,LEVELS,axis=1).swapaxes(0,1))
        tail = np.stack(tail,axis=2)
        tail[:,:,:,:,0] = np.floor(tail[:,:,:,:,0]+.5)
        members = np.concatenate([members,tail],axis=3)
        q = np.concatenate([q,mixture(tail,data['targets'])],axis=2)
    assert x.shape==(len(q[0]),4096,12,2,52)
    x[:,:,:,0] = np.floor(x[:,:,:,0].clip(min=0)+.5)
    x[:,:,:,1] = x[:,:,:,1].clip(0,1)
    return x,q,members


def shifts(fixed,view):
    n = len(fixed['dates'])
    yield 'ordinary',np.arange(n),np.zeros(n,int)
    if view=='archived':
        ix = windows(fixed)
        for lag in LAGS:
            yield str(lag),ix,np.full(len(ix),lag)
        age = fixed['age'][:,0,0]
        stale = np.flatnonzero(age>0)
        yield 'observed',stale,age[stale].astype(int)


def complete_windows(long,q,members,meta):
    """Score weeks 1–4, 5–8 and 9–12 for exactly the same locations and forecast dates."""
    # Choose dates by the original admission archive even in the gap-filled replay.
    # Labels enter eligibility only. No forecast may use them to pick a trajectory.
    take = long['mask'].all(1) & (long['age'][:,0,None,:]==0)
    ix = np.flatnonzero(take.any((1,2)))
    assert 5<len(ix)<50
    loc = long['locations']
    for start in (0,4,8):
        h = slice(start,start+4)
        period = dict(meta,delay=f'current_{start+1}_{start+4}')
        test = subset(long,ix)
        test['dates'] = test['dates'][:,h]
        test['truth'] = test['truth'][:,h]
        test['mask'] = np.broadcast_to(take[ix,None],test['truth'].shape)
        assert (test['mask']<=long['mask'][ix,h]).all()
        rows,issues = weekly(q[:,ix,h],test,period)
        # Store the original issue, even for the last four target weeks.
        for g in issues:
            g['ref'] = g.ref-pd.Timedelta(weeks=start)
        seeds = []
        for c,target in enumerate(test['targets']):
            use = test['mask'][:,:,c] & (loc!='US')
            y = test['truth'][:,:,c][use]
            assert len(y)==4*take[:,c,loc!='US'].sum()
            for seed,v in enumerate(members,SEED):
                value = scores(v[:,ix,h][:,:,:,c][:,use].T,y,c==0)
                seeds.append(dict(**period,seed=seed,target=target,n=len(y),
                                  wis=value.wis.mean(),logwis=value.logwis.mean()))
        yield [r for r in rows if r['group'] in ('states','US','h0','h1','h2','h3')],issues,seeds


def collect(season,prefix,mode):
    DEST.mkdir(parents=True,exist_ok=True)
    folder = DEST/f'{season}-{prefix}.{mode}'
    folder.mkdir(exist_ok=True)
    with np.load(FIXED/'archived'/f'covid-{season}.npz') as f:
        short = {k:f[k] for k in ['dates','locations','truth','mask','age','targets']}
    long = twelve(short)
    rows,issues,paths,seeds = [],[],[],[]
    for view in ('archived','reported'):
        x,q,members = predictions(season,prefix,mode,view,short,long)
        meta = dict(season=season,prefix=prefix,model=mode,view=view)
        if view=='archived':
            ids = np.random.default_rng(968).choice(x.shape[1],128,replace=False)
            np.savez_compressed(folder/'examples.npz',samples=x[:,ids],member=ids,seeds=np.arange(SEED,SEED+8),**long)

        def record(samples,test,info):
            z = path_scores(samples,test,info)
            g = z.assign(area=np.where(z.location=='US','US','states')).groupby([*KEYS,'area','model','ref'])
            paths.append(g.mean(numeric_only=True).assign(n=g.size()).reset_index())

        record(x,long,dict(meta,delay='full12'))
        eligible = long['mask'] & (long['age'][:,None,0,None,:]==0)
        record(x,dict(long,mask=eligible),dict(meta,delay='current_full12'))
        for r,w,s in complete_windows(long,q,members,meta):
            rows.extend(r)
            issues.extend(w)
            seeds.extend(s)
        for delay,ix,lags in shifts(short,view):
            info = dict(meta,delay=delay)
            src = ix-lags
            assert src.min()>=0 and lags.max()<=8
            if delay!='ordinary':
                assert (short['age'][src,0,0]==0).all()
            h = lags[:,None]+np.arange(4)
            test = subset(short,ix)
            np.testing.assert_array_equal(long['dates'][src[:,None],h],test['dates'])
            np.testing.assert_array_equal(long['mask'][src[:,None],h],test['mask'])
            sel = q[:,src[:,None],h]
            assert sel.shape==(len(LEVELS),len(ix),4,2,52)
            a,b = weekly(sel,test,info)
            rows.extend(r for r in a if delay=='ordinary' or r['group'] in ('states','US','h0','h1','h2','h3'))
            issues.extend(b)
            # Within a gap week select the same draw across all weeks, states and both outcomes.
            draws = np.stack([x[i,:,j].swapaxes(0,1) for i,j in zip(src,h)])
            assert draws.shape==(len(ix),4096,4,2,52)
            record(draws,test,info)
            for c,target in enumerate(test['targets']):
                use = test['mask'][:,:,c] & (test['locations']!='US')
                y = test['truth'][:,:,c][use]
                for seed,v in enumerate(members,SEED):
                    qq = v[:,src[:,None],h,c]
                    loss = scores(qq[:,use].T,y,c==0)
                    seeds.append(dict(**info,seed=seed,target=target,n=len(y),wis=loss.wis.mean(),logwis=loss.logwis.mean()))
        del x,q,members
        print(meta,flush=True)
    pd.concat(issues).to_csv(folder/'issues.csv',index=False)
    pd.concat(paths).to_csv(folder/'paths.csv',index=False)
    pd.DataFrame(seeds).to_csv(folder/'seeds.csv',index=False)
    pd.DataFrame(rows).to_csv(folder/'weekly.csv',index=False)


def same_calendar(d):
    # Match the forecast weeks 52 weeks apart. Separately show the summer
    # 2025 wave, which has no summer 2024 counterpart with admission reports.
    data = d[d.delay.str.startswith('current_')].copy()
    dates = pd.to_datetime(data.ref)
    first = data.season=='2024-2025'
    offset = pd.Timedelta(weeks=52)
    shared = set(dates[first]) & set(dates[~first]-offset)
    assert len(shared)==24
    matched = dates.where(first,dates-offset).isin(shared)
    summer = (~first)&(dates<pd.Timestamp('2025-10-01'))
    assert not (matched & summer).any() and dates[summer].nunique()==8
    data['period'] = np.select([matched,summer],['matched','summer_2025'],default='other')
    for metric in ['wis','logwis']:
        data[metric] *= data.n
    by = data[data.period!='other'].groupby(KEYS+['model','period'])
    totals = by[['wis','logwis','n']].sum(min_count=1)
    totals[['wis','logwis']] = totals[['wis','logwis']].div(totals.n,axis=0)
    totals.assign(issues=by.size()).to_csv(OUT/f'{STEM}-calendar.csv')


def rank():
    pairs = [(m,'block') for m in MODES if m!='block'] + [('joint',m) for m in ('weekly','four','twelve')]
    pairs += [('four','weekly'),('twelve','weekly')]
    if FORWARD:
        pairs = [(m,'none-0') for m in MODES[1:5]]
        pairs.extend([('joint-weekly','none-weekly'),('joint-0','joint-weekly'),('none-0','none-weekly')])
    elif BALANCE:
        pairs = [(f'{k}-50',f'{k}-20') for k in ('none','joint','symmetric_joint')]
        for share in (20,50):
            pairs.extend((f'{a}-{share}',f'{b}-{share}') for a,b in (
                ('symmetric_joint','joint'),('symmetric_joint','none'),('joint','none')))
    elif LONG:
        pairs = [('block-scaled','block')]
        for mode in MODES[2:]:
            size,w = mode.split('-')
            pairs.append((mode,'block' if size=='none' else 'block-scaled'))
            if w!='0':
                pairs.append((mode,size+'-0'))
            if size=='joint':
                pairs.append((mode,'none-'+w))
        pairs.append(('joint-2','none-0'))
    for suffix in ['weekly','seeds','issues','paths']:
        d = pd.concat(pd.read_csv(DEST/f'{s}-{p}.{m}'/(suffix+'.csv'),dtype={'delay':str}) for s,p,m in CASES)
        keys = KEYS+dict(weekly=['group'],seeds=['seed'],issues=['ref'],paths=['area','ref'])[suffix]
        assert not d.duplicated(keys+['model']).any()
        assert d.groupby(keys).size().eq(len(MODES)).all() and d.groupby(keys).n.nunique().eq(1).all()
        if suffix=='weekly':
            print(d.query("group=='states' and target.str.startswith('nhsn') and view=='archived' and prefix==@PREFIX[1]")
                  .pivot(index='model',columns=['season','delay'],values='wis').round(2).to_string())
        if suffix in ('weekly','seeds'):
            d.to_csv(OUT/f'{STEM}-{suffix}.csv',index=False)
            continue
        if suffix=='issues':
            same_calendar(d)
        if suffix=='paths':
            # Three states lack complete admission labels early in 2024–25.
            group = KEYS+['area','model']
            cols = d.columns.difference(group+['ref','n'])
            sums = d[cols].mul(d.n,axis=0).groupby([d[k] for k in group]).sum(min_count=1)
            counts = d.groupby(group).n.sum()
            sums.div(counts,axis=0).assign(n=counts).to_csv(OUT/f'{STEM}-paths.csv')
            d = d[d.area=='states']
        rows = []
        for key,g in d[d.delay!='observed'].groupby(KEYS):
            dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D').strftime('%Y-%m-%d')
            ix = pd.MultiIndex.from_product([dates,MODES],names=['ref','model'])
            values = g.set_index(['ref','model']).select_dtypes(include='number')
            full = values.reindex(ix,fill_value=0).reset_index()
            metrics = ['wis','logwis'] if suffix=='issues' else [
                'peak_week_rps','peak_wis','total_wis','large_brier','reversal_brier']
            if LONG and suffix=='paths' and key[3].endswith('full12'):
                metrics.extend(['long_change_wis','drop_brier'])
            for metric in metrics:
                if g[metric].isna().all():
                    continue
                for row in compare(full,pairs,metric,**dict(zip(KEYS,key))):
                    rows.append(dict(row,issues=g.ref.nunique()))
        pd.DataFrame(rows).to_csv(OUT/f'{STEM}-{suffix}-uncertainty.csv',index=False)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(*CASES[int(sys.argv[2])])
    elif sys.argv[1]=='rank':
        rank()
        if FORWARD:
            from long_weights import evaluate
            import declines
            evaluate()
            declines.evaluate()
    else:
        planned = {root:{j['name']:j for j in read_jobs(root)} for root in {ROOT,SHORT}}
        for p in PREFIX:
            for m in MODES:
                root,name = source(p,m)
                assert planned[root][name]['seeds']==list(range(SEED,SEED+8))
        todo = [i for i,(s,p,m) in enumerate(CASES) if not (DEST/f'{s}-{p}.{m}'/'weekly.csv').exists()]
        print(len(CASES),'season and model combinations,',len(todo),'remaining')
        print(','.join(map(str,todo)))

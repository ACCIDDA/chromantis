"""Does earlier flu growth in states linked by commuters add to local, neighbor and US histories?"""
from itertools import product
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

import trees
from chromantis.dataset.build import for_hub
from fall import OUT, scores
from issue_uncertainty import compare
from lab_trees import index, RATES, predictions
from paths import nearest
from trees import P, S, PANEL, BAGS, VIEWS, cv, load, forecast_labels, sha256

ROOT = trees.ROOT.with_name('rp16-commuting')
URL = 'https://www2.census.gov/programs-surveys/demo/tables/metro-micro/2015/commuting-flows-2015/table1.xlsx'
SHA = 'f98b113197b8426fdf707bbffc219a27ae55842222bc67932210c9fe8fc47610'
ARMS = ['mask','equal','nearest','commute']
JOBS = list(product(ARMS,P.folds,BAGS,RATES))


def matrix(locations):
    # Census ACS 2011–15 Table 1. File Last-Modified 2018-11-14. Use only state pairs.
    source = ROOT/'table1.xlsx'
    assert sha256(source)==SHA
    geo = pd.read_csv('data/metadata/locations.csv',dtype=str).set_index('abbreviation')
    codes = geo.loc[locations,'location'].astype(int).to_list()
    assert len(set(codes))==51 and 72 not in codes
    flows = np.zeros((51,51),dtype=np.int64)
    lookup = {v:i for i,v in enumerate(codes)}
    with ZipFile(source) as f:
        strings = [''.join(c.itertext()) for c in ElementTree.fromstring(f.read('xl/sharedStrings.xml'))]
        for _,row in ElementTree.iterparse(f.open('xl/worksheets/sheet1.xml')):
            if not row.tag.endswith('}row'):
                continue
            cells = {c.get('r')[0]:strings[int(c[0].text)] if c.get('t')=='s' else c[0].text
                     for c in row if len(c) and c.get('r')[0] in 'AEGI'}
            if row.get('r')=='7':
                assert cells==dict(A='State FIPS Code',E='State FIPS Code',G='State Name',I='Workers in Commuting Flow')
            elif cells.get('G')=='Other workplace outside of the U.S.':
                assert 'E' not in cells
            elif int(row.get('r'))>=8 and 'I' in cells:
                a,b = int(cells['A']),int(cells['E'])
                if a in lookup and b in lookup:
                    flows[lookup[a],lookup[b]] += int(cells['I'])
            row.clear()
    assert (flows.diagonal()>0).all()
    pd.DataFrame(flows,index=locations,columns=locations).rename_axis('residence').to_csv(ROOT/'state-flows.csv')
    return flows


def networks(states):
    commute = matrix(states)
    linked = commute+commute.T
    np.fill_diagonal(linked,0)
    local = np.zeros_like(linked)
    np.put_along_axis(local,nearest(states),1,axis=1)
    nets = np.stack([1-np.eye(len(states)),local,linked])
    assert (nets.sum(2)>0).all() and not nets.diagonal(axis1=1,axis2=2).any()
    return nets/nets.sum(2,keepdims=True)


def features(x,weights):
    # The existing pooled design stores six weeks of fourth-root levels in columns 3–8.
    # Use two-week changes ending at the most recent Saturday and one week earlier.
    history = x[:,0,:,:-1,3:9]
    np.testing.assert_allclose(history[...,5]-history[...,3],x[:,0,:,:-1,10],atol=3e-7)
    growth = history[...,4:6]-history[...,2:4]
    growth = growth.transpose(0,2,1,3).reshape(len(x),51,4)
    blocks = []
    for w in weights:
        mass = w@np.isfinite(growth)
        avg = (w@np.nan_to_num(growth))/np.maximum(mass,1e-12)
        # Discard changes with less than half the original source weight available.
        blocks.append((mass,np.where(mass>=.5,avg,0)))
    # Give every arm the same information about availability on all three networks.
    z = np.concatenate([a for a,_ in blocks]+[b for _,b in blocks],axis=-1)
    return np.pad(z,((0,0),(0,1),(0,0)))[:,None,None].astype('float32')


def prepare():
    panel = load(PANEL)
    locs = panel['locations']
    assert locs[-1]=='US'
    weights = networks(locs[:-1])
    dates = panel['dates'].astype('datetime64[D]')
    archive = for_hub(panel,'flusight')
    issued = archive['issuance_dates'].astype('datetime64[D]')
    targets = [list(panel['target_names']).index(t) for t in P.targets]
    audit = []
    for season in P.folds:
        train = forecast_labels(P,S,cv.fold(panel,P,S,season).train)
        keep = np.isin(cv.week_roles(dates,P,S,season),['fit','validation'])
        assert not (P.fold_labels(dates[keep])==season).any()
        bank = trees.ReportingErrors(panel,P,S,season,keep)
        mask = np.stack([e['target_available'] for e in train]).astype(bool)
        with np.load(trees.ROOT/f'{season}-test.npz') as test:
            np.testing.assert_array_equal(test['locations'],locs)
            # Audit the real Wednesday support. Corrections may change levels but never fill a gap.
            ref = test['dates'][:,0].astype('datetime64[D]')
            issue = np.searchsorted(issued,ref-3)
            when = ref[:,None]+7*np.arange(-6,0)
            h = np.searchsorted(dates,when)
            np.testing.assert_array_equal(issued[issue],ref-3)
            np.testing.assert_array_equal(dates[h],when)
            raw = archive['asof_targets'][issue[:,None],h][...,targets].transpose(0,3,2,1)
            np.testing.assert_array_equal(np.isfinite(raw),np.isfinite(test['archived'][:,0,:,:,3:9]))
            for i,day in enumerate(ref):
                for c,target in enumerate(P.targets):
                    ok = np.isfinite(raw[i,c,:-1])
                    audit.append(dict(season=season,ref=day,cutoff=archive['forecast_cutoff_utc'][issue[i]],
                                      target=target,current=(ok[:,5]&ok[:,3]).sum(),lagged=(ok[:,4]&ok[:,2]).sum()))
            z = np.stack([features(test[v],weights) for v in VIEWS])
            for bag in BAGS:
                simulated = bank.batch(train,np.random.default_rng(552+bag))
                x,_ = trees.design(simulated,test['unit'])
                with np.load(trees.ROOT/f'{season}-train-{bag}.npz') as cached:
                    np.testing.assert_allclose(x[mask],cached['X'],atol=1e-6)
                extra = np.broadcast_to(features(x,weights),(*mask.shape,24))[mask]
                np.savez_compressed(ROOT/f'{season}-{bag}.npz',train=extra,test=z)
    audit = pd.DataFrame(audit)
    audit.to_csv(OUT/'commuting-availability.csv',index=False)
    print(audit.groupby(['season','target'])[['current','lagged']].sum())


def fit(i):
    arm,season,bag,rate = JOBS[i]
    with np.load(ROOT/f'{season}-{bag}.npz') as data:
        start = 8+4*ARMS.index(arm)
        cols = list(range(12)) + ([] if arm=='mask' else list(range(start,start+4)))
        extra = [data[k][...,cols] for k in ['train','test']]
    trees.fit(index(season,bag,rate),extra,ROOT/arm)


def rank():
    rows,issues = [],[]
    for season in P.folds:
        with np.load(trees.ROOT/f'{season}-test.npz') as f:
            for arm in ['original',*ARMS]:
                for (rate,step),raw in predictions(season,arm,ROOT):
                    q = raw.copy()
                    q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
                    q[:,:,:,1] = q[:,:,:,1].clip(0,.25)
                    for c,target in enumerate(f['targets']):
                        mask = f['mask'][:,:,c]
                        i,h,l = np.nonzero(mask)
                        state = f['locations'][l]!='US'
                        y = f['truth'][:,:,c][mask]
                        fresh = (f['age'][i,:,l]==0).all(1)
                        groups = dict(states=state,US=~state,both=state&fresh,gap=state&~fresh,
                                      later=state&(h>=2),**{f'h{k}':state&(h==k) for k in range(4)})
                        for j,view in enumerate(VIEWS):
                            stat = scores(q[j,:,:,c][mask],y,c==0)
                            meta = dict(season=season,target=target,inputs=view,model=arm,rate=rate,step=step)
                            for label,use in groups.items():
                                if use.any():
                                    rows.append(dict(**meta,group=label,n=use.sum(),**stat[use].mean().to_dict()))
                            if rate=='pooled':
                                for label in ['states','later']:
                                    use = groups[label]
                                    by = stat[use].assign(ref=f['dates'][i[use],0]).groupby('ref')
                                    issues.append(by[['wis','logwis']].mean().assign(n=by.size(),group=label,**meta).reset_index())
    data = pd.DataFrame(rows)
    data.to_csv(OUT/'flu-commuting.csv',index=False)
    pairs = [('commute',m) for m in ['nearest','equal','mask','original']]+[('mask','original')]
    tests = []
    for (season,target,view,group),g in pd.concat(issues).groupby(['season','target','inputs','group']):
        for metric in ['wis','logwis']:
            if g[metric].notna().all():
                tests.extend(compare(g,pairs,metric,season=season,target=target,inputs=view,group=group))
    pd.DataFrame(tests).to_csv(OUT/'flu-commuting-uncertainty.csv',index=False)
    print(data.query("rate=='pooled' and group=='states'").pivot(
        index=['season','target','inputs'],columns='model',values='wis').round(5))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='fit':
        fit(int(sys.argv[2]))
    elif sys.argv[1]=='rank':
        rank()
    else:
        todo = [i for i,(arm,s,b,r) in enumerate(JOBS) if not (ROOT/arm/f'pred-{index(s,b,r)}.npz').exists()]
        print(len(JOBS),'commuting comparison fits,',len(todo),'remaining')
        print(','.join(map(str,todo)))

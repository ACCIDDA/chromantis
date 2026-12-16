"""Weekly issues through Dec 9 only. Use the original pre-edit files, not a present-day surrogate."""
from pathlib import Path
import numpy as np
import pandas as pd
from score import ROOT, KEYS, SUB, LEVELS, metrics

OUT = ROOT/'archive'
OUT.mkdir(exist_ok=True)
REFS = pd.date_range('2026-10-10','2026-12-12',freq='7D')
FLU = 'wk inc flu hosp'
ED = 'wk inc flu prop ed visits'
FOLDER = Path('production/hubs/FluSight-forecast-hub')
DATES = ['Oct 07','Oct 14','Oct 21','Oct 28','Nov 04','Nov 11','Nov 18','Nov 25','Dec 02','Dec 09']
LABELS = ['Eight models → B7','Bes','B7','B7','Bes, half correction','B7','B7, half correction',
          'Masked A + edits','No calendar','No calendar + edits']
NAMES = ['Initial','Submitted','New','50/50','Earlier B7','Calendar-free']


def quantiles(path):
    d = pd.read_csv(path,dtype=str)
    d = d[d.target.isin([FLU,ED]) & (d.output_type=='quantile')].copy()
    d['output_type_id'] = d.output_type_id.astype(float)
    d['value'] = d.value.astype(float)
    assert ((pd.to_datetime(d.target_end_date)-pd.to_datetime(d.reference_date)).dt.days == d.horizon.astype(float)*7).all()
    q = d.pivot(index=KEYS,columns='output_type_id',values='value')[LEVELS]
    assert len(q)==52*4*2 and q.notna().all().all() and (np.diff(q,axis=1)>=0).all()
    return q


def flu():
    obs = []
    for target,fn in [(FLU,'target-hospital-admissions'),(ED,'target-ed-visits-prop')]:
        o=pd.read_csv(FOLDER/'target-data'/f'{fn}.csv', dtype={'location':str})
        obs.append(o.assign(target=target).rename(columns={'date':'target_end_date','value':'observation'})[KEYS[1:]+['observation']])
    obs = pd.concat(obs)
    scores, forecasts, source = [],[],[]
    for ref in REFS:
        issue = str((ref-pd.Timedelta(days=3)).date())
        ref = str(ref.date())
        fn = ref+'-ACCIDDA-Chromantis.csv'
        sent = SUB/ref/fn
        original = SUB/ref/'superseded'/fn
        if ref=='2026-12-12':
            original = Path('production/output/2026-12-09/combined-masked-a-cal0-cs050-20261202')/fn
        elif not original.exists():
            original = sent
        a,b = quantiles(original),quantiles(sent)
        new,early,cal = (quantiles(ROOT/k/issue/fn) for k in ['holidays','b7','flusight'])
        assert all(q.index.equals(b.index) for q in (a,new,early,cal))
        equal = (new+early)/2
        count = equal.index.get_level_values('target')==FLU
        equal.loc[count] = np.floor(equal.loc[count]+.5)
        source.append(dict(issued=issue,reference_date=ref,initial=str(original),submitted=str(sent),
                           changed_tasks=int((~np.isclose(a,b,rtol=0,atol=1e-10)).any(1).sum())))
        for name,q in zip(NAMES,[a,b,new,equal,early,cal]):
            scores.append(metrics(q,obs,name))
            forecasts.append(q[[.05,.5,.95]].rename(columns={.05:'q05',.5:'median',.95:'q95'}).reset_index().assign(model=name,issued=issue))
    f=pd.concat(forecasts,ignore_index=True).merge(obs,on=KEYS[1:],how='left',validate='many_to_one')
    f.to_csv(OUT/'flu-forecasts.csv',index=False)
    pd.DataFrame(source).to_csv(OUT/'flu-original-files.csv',index=False)
    d=pd.concat(scores,ignore_index=True)
    d['area']=np.where(d.location=='US','US','states')
    assert d.groupby(KEYS).model.nunique().eq(len(NAMES)).all()
    return d,f


def metro():
    # First week uses different file and directory names. Keep the fixed 50/50 draw.
    obs = pd.read_csv('production/hubs/flu-metrocast/target-data/latest-data.csv').dropna()
    rows=[]
    for folder in sorted(SUB.glob('2026-*/metrocast')):
        ref=folder.parent.name
        if not '2026-10-24'<=ref<='2026-12-12':
            continue
        first = ref=='2026-10-24'
        def read(path):
            d=pd.read_parquet(path)
            d=d[d.target=='Flu ED visits pct'].copy()
            for k in KEYS[:2]:
                d[k]=d[k].astype(str)
            h=(pd.to_datetime(d.target_end_date)-pd.Timestamp(ref)).dt.days//7
            return d[h.between(0,3)].pivot(index=KEYS,columns='output_type_id',values='value')
        stem=ref+'-ACCIDDA-Chromantis'
        a=read(folder/(stem+'.parquet') if first else folder/'winner'/(stem+'.parquet'))
        b=read(folder/('full-season' if first else 'fullseason')/(stem+'-fullseason.parquet')).loc[a.index]
        sent=read(folder/(stem+('-submitted' if first else '')+'.parquet')).loc[a.index]
        ids=[f'S{i}' for i in range(1,101)]
        rng=np.random.default_rng(0)
        avg=pd.concat([v[rng.choice(ids,50,replace=False)] for v in [a,b]],axis=1,ignore_index=True)
        for name,v in [('Four-week',a),('Submitted',sent),('50/50',avg)]:
            assert v.shape==(412,100) and v.notna().all().all()
            rows.append(metrics(v.quantile(LEVELS,axis=1).T,obs,name))
        if ref>='2026-11-14':
            ca = folder/('california' if ref=='2026-11-14' else 'california-nhsn')/(ref+'-california.parquet')
            for name,path in [('Initial',ca),('Submitted',folder/(stem+'.parquet'))]:
                v=pd.read_parquet(path)
                v=v[v.target=='Flu hosp admits'].copy()
                for k in KEYS[:2]:
                    v[k]=v[k].astype(str)
                h=(pd.to_datetime(v.target_end_date)-pd.Timestamp(ref)).dt.days//7
                q=v[h.between(-1,3)].pivot(index=KEYS,columns='output_type_id',values='value')
                assert q.shape==(35,100) and q.notna().all().all()
                rows.append(metrics(q.quantile(LEVELS,axis=1).T,obs,name))
    return pd.concat(rows).assign(area='local')


def summarize(d,hub):
    rows=[]
    for (area,target),g in d.groupby(['area','target']):
        # Score every available replay, with a separate matched table if filings started later.
        sub=g[g.model=='Submitted']
        for cohort,x in [('All',g),('Filed dates',g[g.reference_date.isin(sub.reference_date.unique())])]:
            if cohort=='Filed dates' and g.reference_date.nunique()==sub.reference_date.nunique():
                continue
            for ref,grp in [('All',x),*x.groupby('reference_date')]:
                for name,v in grp.groupby('model'):
                    mult=100 if 'prop ed visits' in target else 1
                    rows.append(dict(hub=hub,area=area,target=target,cohort=cohort,reference_date=ref,
                        issued='All' if ref=='All' else str((pd.Timestamp(ref)-pd.Timedelta(days=3)).date()),
                        model=name,weeks=v.reference_date.nunique(),tasks=len(v),horizons=','.join(map(str,sorted(v.h.unique()))),
                        wis=v.wis.mean()*mult,log1p_wis=v.logwis.mean() if target.endswith(('hosp','admits')) else np.nan,
                        units='admissions' if target.endswith(('hosp','admits')) else 'percentage points',
                        coverage90=v.c90.mean(),median_bias=v.bias.mean()*mult))
    return pd.DataFrame(rows)


if __name__=='__main__':
    d,f=flu()
    d.to_csv(OUT/'flu-task-scores.csv',index=False)
    tables=[summarize(d,'FluSight')]
    for hub,key in [('covid','national'),('rsv','neighbors')]:
        t=pd.read_csv(ROOT/'scores'/f'{hub}-tasks.csv',dtype={'location':str})
        t.model=t.model.replace({key:'New','submitted':'Submitted',hub:'Current release'})
        tables.append(summarize(t,hub.upper()))
    tables.append(summarize(metro(),'MetroCast'))
    result=pd.concat(tables,ignore_index=True)
    result.to_csv(OUT/'all-issues.csv',index=False)
    print(result.query("reference_date=='All' and area!='US' and cohort=='All'")[['hub','target','model','weeks','tasks','wis','log1p_wis','coverage90']].round(5).to_string(index=False))

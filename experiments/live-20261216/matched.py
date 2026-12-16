"""Compare actual filings and fixed models on identical tasks, with a separate fitting-season diagnostic."""
import numpy as np
import pandas as pd
from score import ROOT, KEYS, SUB, LEVELS, metrics

S=ROOT/'scores'
F=ROOT/'fit-window'
MODELS={'flusight':['flusight','holidays','b7','shifted'],'covid':['covid','national'],'rsv':['rsv','neighbors']}
REFS=pd.date_range('2026-10-17',periods=9,freq='7D')
GEO=pd.read_csv('production/hubs/FluSight-forecast-hub/auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location

def read(p):
    d=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p,dtype={'location':str,'output_type_id':str})
    d=d[d.output_type.eq('quantile') & d.target.str.startswith('wk inc ')].copy()
    for k in KEYS[:2]:d[k]=d[k].astype(str)
    d.output_type_id=d.output_type_id.astype(float)
    q=d.pivot(index=KEYS,columns='output_type_id',values='value')[LEVELS]
    assert len(q)==416 and q.notna().all().all()
    return q

def live(hub):
    old=pd.read_csv(S/f'{hub}-tasks.csv',dtype={'location':str})
    obs=old[KEYS[1:]+['observation']].drop_duplicates()
    q={}
    for k in MODELS[hub]+['submitted']:
        data=[]
        for ref in REFS:
            day=(ref-pd.Timedelta(days=3)).date().isoformat()
            ext='parquet' if k=='submitted' and hub!='flusight' else 'csv'
            f=f'{ref.date()}-ACCIDDA-Chromantis.{ext}'
            p=SUB/str(ref.date())/('' if hub=='flusight' else hub)/f if k=='submitted' else ROOT/k/day/f
            if not p.exists() and k=='submitted' and hub=='covid' and ref<pd.Timestamp('2026-11-07'):continue
            data.append(read(p))
        q[k]=pd.concat(data).sort_index()
        a=metrics(q[k],obs,k).set_index(KEYS).wis.sort_index()
        b=old[old.model==k].set_index(KEYS).wis.sort_index()
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
    return q,obs

def fitted(hub,folder):
    q={}
    # Score all models on the same labels from the challenger's frozen fitting panel.
    for k in MODELS[hub]:
        with np.load(folder/(k+'.npz')) as a:
            pathogen='flu' if hub=='flusight' else hub
            targets=[f'wk inc {pathogen} hosp',f'wk inc {pathogen} prop ed visits']
            locations=GEO.loc[a['locs']].to_numpy()
            dates=a['dates'].astype(str)
            assert dates.shape==((36 if folder==F else 18),4)
            assert (pd.to_datetime(a['days'])+pd.Timedelta(days=3)==pd.to_datetime(dates[:,0])).all()
            # Include the same issue/horizon combinations as were observable on Dec 16.
            ids=np.indices((len(dates),4,2,52)).reshape(4,-1)
            w,h,t,l=ids[:,(ids[0]%9+ids[1])<9]
            idx=pd.MultiIndex.from_arrays([dates[w,0],dates[w,h],locations[l],np.array(targets)[t]],names=KEYS)
            q[k]=pd.DataFrame(a['q'][:,w,h,t,l].T,index=idx,columns=LEVELS).sort_index()
            truth=pd.Series(np.where(a['mask'][w,h,t,l],a['truth'][w,h,t,l],np.nan),index=idx,name='observation').sort_index()
            if k==MODELS[hub][1]:
                obs=truth.reset_index()[KEYS[1:]+['observation']].drop_duplicates()
                assert not obs.duplicated(KEYS[1:]).any()
            if k==hub:baseline=truth
            else:print(folder.name,hub,k,'different labels',sum(~np.isclose(baseline,truth,equal_nan=True)))
    return q,obs

def compare(hub,q,obs,period,base):
    candidate=MODELS[hub][1]
    common=q[base].index
    assert all(common.isin(v.index).all() for v in q.values())
    q={k:v.loc[common] for k,v in q.items()}
    def blend(a,b):
        half=(q[a]+q[b])/2
        counts=half.index.get_level_values('target').str.endswith('hosp')
        half.loc[counts]=np.floor(half.loc[counts]+.5)
        return half
    q['current+new']=blend(hub,candidate)
    if hub=='flusight':q['b7+new']=blend('b7',candidate)
    if 'submitted' in q:q['submitted+new']=blend('submitted',candidate)
    scores=pd.concat([metrics(v,obs,k) for k,v in q.items()],ignore_index=True)
    scores['area']=np.where(scores.location=='US','US','states')
    scores['period']=period
    scores['hub']=hub
    return scores

def run():
    scores=[]
    for hub in MODELS:
        q,obs=live(hub)
        scores.append(compare(hub,q,obs,'as filed', 'submitted'))
        if hub=='covid':
            del q['submitted']
            scores.append(compare(hub,q,obs,'nine issues',hub))
        for folder,period in [(ROOT/'heldout','held out'),(F,'training seasons')]:
            if not all((folder/(k+'.npz')).exists() for k in MODELS[hub]):continue
            q,obs=fitted(hub,folder)
            scores.append(compare(hub,q,obs,period,hub))
            if hub=='covid':
                refs=sorted(q[hub].index.get_level_values('reference_date').unique())
                keep=[d for j,d in enumerate(refs) if j%9>=3]
                tail={k:a[a.index.get_level_values('reference_date').isin(keep)] for k,a in q.items()}
                scores.append(compare(hub,tail,obs,period+' six',hub))
    df=pd.concat(scores,ignore_index=True)
    rows=[]
    for (period,hub,area,t),g in df.groupby(['period','hub','area','target']):
        base='submitted' if period=='as filed' else hub
        for k,v in g.groupby('model'):
            a=v.merge(g[g.model==base],on=KEYS,validate='1:1',suffixes=('','_base'))
            assert len(a)==len(v)==len(g[g.model==base])
            w=a.groupby('reference_date')[['wis','wis_base']].sum()
            loo=w.sum()-w
            rows.append(dict(period=period,hub=hub,area=area,target=t,model=k,baseline=base,
                first_reference=w.index.min(),last_reference=w.index.max(),latest_target=a.target_end_date.max(),
                issues=len(w),n=len(a),wis=a.wis.mean()*(100 if t.endswith('visits') else 1),logwis=a.logwis.mean(),
                change=100*(a.wis.mean()/a.wis_base.mean()-1),log_change=100*(a.logwis.mean()/a.logwis_base.mean()-1),
                coverage90=a.c90.mean(),wins=(w.wis<w.wis_base).sum(),worst_loo=100*(loo.wis/loo.wis_base-1).max()))
    out=pd.DataFrame(rows)
    out.to_csv(S/'submission-and-fit.csv',index=False)
    print(out[(out.area=='states')&out.target.str.endswith('hosp')][['period','hub','model','issues','n','wis','logwis','change','wins','worst_loo']].round(4).to_string(index=False))
    df.loc[df.target.str.endswith('visits'),'wis']*=100
    df.groupby(['period','hub','area','target','model','reference_date']).agg(tasks=('wis','size'),wis=('wis','mean'),logwis=('logwis','mean')).to_csv(S/'submission-by-week.csv')
    if (F/'losses.csv').exists():
        loss=pd.read_csv(F/'losses.csv')
        assert len(loss)==701 and not loss.duplicated(['model','recipe','seed']).any()
        log=loss.groupby(['model','recipe']).agg(fits=('seed','size'),mean_last_loss=('loss','mean'),sd=('loss','std'),median_epoch=('epoch','median'))
        log.to_csv(S/'optimizer-loss.csv')
        # A release may mix recipes with incompatible training objectives.
        single=log.reset_index().groupby('model').mean_last_loss.agg(['mean','size'])
        single=single[single['size']==1]['mean']
        report=out[out.period.isin(['as filed','nine issues'])].copy()
        report['fit_period']=np.where((report.hub=='covid')&(report.period=='as filed'),'training seasons six','training seasons')
        keys=['hub','model','area','target','fit_period']
        fit=out[out.period.str.startswith('training')].rename(columns={'period':'fit_period'})
        report=report.merge(fit[keys+['wis','logwis','n','issues']],on=keys,how='left',suffixes=('','_fit'),validate='m:1')
        held=out[out.period.str.startswith('held out')].copy()
        held['fit_period']=held.period.str.replace('held out','training seasons')
        report=report.merge(held[keys+['wis','logwis','n','issues']],on=keys,how='left',suffixes=('','_heldout'),validate='m:1')
        report['mean_final_training_loss']=report.model.map(single)
        report.to_csv(S/'submission-with-fit-columns.csv',index=False)

if __name__=='__main__':run()

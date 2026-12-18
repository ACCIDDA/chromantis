"""Can the ED trend inside a draw inform its admission trend?

Compare at fixed weekly distributions. A tilt only changes a member's rank
using that same member's ED and admission paths. A separate comparison adds
the same random slope to both outcomes. Use current admission reports.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from count_noise import normal, slope_shocks, movement
from fall import LEVELS, OUT, loss
from issue_uncertainty import compare
from peak_lag import scores as lag_scores
from trajectory import metrics, direction

PILOT = Path('data/experiments/rp16-covid-movement/rises')
# After the pilot, compare short_drift with original on both learning rates.
# Check change WIS and coverage against peak lag, direction and the count of
# states rising together. Freeze the admission and ED quantiles throughout.
CONFIRM = ('original','shared','drift','short','short_drift','deviation_drift')
TEMPLATES = [f'growth.{r}.paths.changes.none' for r in ('base','slow')]


def variants(x,day,confirm=False):
    yield 'original',x
    yield 'shared',dict(slope_shocks(x,day))['shared_slope']
    time = (np.arange(4)-1.5)[:,None]
    rank = normal(x)
    a,ed = rank[:,:,0],rank[:,:,1]
    slope = (ed*time).sum(1,keepdims=True)/5
    slope = slope/np.maximum(.01,slope.std(axis=0,keepdims=True))
    residual = ed-ed.mean(1,keepdims=True)
    # Borrow the within-pair deviations alone to avoid forcing the two
    # outcomes to rise together. Use an independent admission drift.
    short = (ed-ed[:,[1,0,3,2]])/2
    rng = np.random.default_rng([190621,int(np.datetime64(day,'D').astype(int))])
    shock = rng.standard_normal((len(x),1,2,52))[:,:,0]
    national = .30*time*shock[...,[-1]]
    shock[...,:-1] = (shock[...,:-1]+shock[...,[-1]])/np.sqrt(2)
    drift = .30*time*shock
    values = np.sort(x[:,:,0],axis=0)
    for key,change in [('weak',.10*slope*time),('medium',.20*slope*time),
                       ('strong',.30*slope*time),('deviation',.5*residual),
                       ('level',.5*ed),('level_slope',.5*ed+.20*slope*time),
                       ('short',.5*short),('drift',drift),('short_drift',.5*short+drift),
                       ('deviation_drift',.5*residual+drift),
                       ('national',national),('short_national',.5*short+national),
                       ('deviation_national',.5*residual+national)]:
        if confirm and key not in CONFIRM:
            continue
        new = x.copy()
        order = np.argsort(a+change,axis=0,kind='stable')
        np.put_along_axis(new[:,:,0],order,values,axis=0)
        yield key,new


def evaluate(x,f,i,confirm=False):
    day = f['dates'][i,0]
    assert f['locations'][-1]=='US'
    assert (f['age'][i,0]==f['age'][i,0,0]).all()
    valid = f['mask'][i].all((0,1))
    if not valid[:-1].any() or f['age'][i,0,0]!=0:
        return
    values = np.sort(x,axis=0)
    take = valid & (f['locations']!='US')
    y = f['truth'][i][:,:,take].transpose(2,0,1)
    past = f['past'][i][:,take].T
    rise = np.isfinite(past)
    def up(z):
        first,last = z[...,:2,:].mean(-2),z[...,2:,:].mean(-2)
        return last-first>=np.maximum(.1*first,[5.,.0005])
    for name,z in variants(x,day,confirm):
        np.testing.assert_array_equal(np.sort(z,axis=0),values)
        if name!='shared':
            np.testing.assert_array_equal(z[:,:,1],x[:,:,1])
        a = z[:,:,:,take].transpose(3,0,1,2)
        # Lag between first maxima. Positive means admissions peak later.
        lag = lag_scores(z,f,i,f['past'][i],name)[0]
        lag = lag[lag.location!='US']
        np.testing.assert_array_equal(lag.location,f['locations'][take])
        row = dict(ref=day,model=name,n=len(y),n_either=rise.any(1).sum(),
                   lag=lag.lag_rps.mean(),same=lag.same_prob.mean(),observed=lag.same_actual.mean(),
                   joint_brier=lag.joint_brier.mean(),lag_rise=lag.loc[lag.rising,'lag_rps'].mean())
        if take.sum()==51:
            for key,p,t in [('states_up',up(a)[...,0],up(y)[:,0]),
                            ('states_both',up(a).all(-1),up(y).all(-1))]:
                row[key] = loss(np.quantile(p.sum(0),LEVELS)[None],np.array([t.sum()]))[0]
        for c,k in enumerate(['adm','ed']):
            r = rise[:,c]
            b,obs = a[:,:,:,c],y[:,:,c]
            m = metrics(b,obs,c==0)
            moves = movement(b,obs,c==0)
            row[k+'_rising'] = r.sum()
            for key in ['peak_week_rps','peak_wis','large_brier']:
                row[k+'_'+key] = m[key].mean()
            for key in ['movement_c90','movement_wis']:
                row[k+'_'+key] = moves[key].mean()
            if r.any():
                row[k+'_direction'] = direction(b[r],obs[r],past[r,c],c==0)['direction_rps'].mean()
        yield row


def summary(d,stage):
    keys = ['season','inputs','rate','ref']
    assert not d.duplicated([*keys,'model']).any()
    assert d.groupby(keys).model.nunique().eq(d.model.nunique()).all()
    d.to_csv(OUT/f'covid-link-{stage}-issues.csv',index=False)
    rows = []
    for key,g in d.groupby(['season','inputs','rate','model']):
        row = dict(zip(['season','inputs','rate','model'],key))
        for col in g.select_dtypes(include='number'):
            if col in ('n','n_either','adm_rising','ed_rising'):
                row[col] = g[col].sum()
                continue
            w = {'lag_rise':'n_either','adm_direction':'adm_rising','ed_direction':'ed_rising'}.get(col,'n')
            if col.startswith('states_'):
                row[col] = g[col].mean()
            else:
                assert g.loc[g[w]>0,col].notna().all()
                row[col] = (g[col]*g[w]).sum()/g[w].sum()
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/f'covid-link-{stage}.csv',index=False)
    print(result.query("inputs=='archived'").groupby(['model','season'])[
        ['lag','adm_movement_c90','adm_direction','adm_movement_wis','adm_peak_week_rps','states_both']
        ].mean().unstack().round(4).to_string())


def pilot():
    rows = []
    files = sorted(PILOT.glob('*-archived-*/paired-members.npz'))
    if not files:
        files = sorted(PILOT.glob('*-archived-*/examples.npz'))
    assert len(files)==4
    for path in files:
        season,rate = path.parent.name.split('-archived-')
        with np.load(path) as data:
            f = {k:data[k] for k in ['quarter_changes','dates','age','mask','locations','truth','past','targets']}
        for i,x in enumerate(f['quarter_changes']):
            assert len(x)==128
            rows.extend(dict(season=season,inputs='archived',rate=rate,**r) for r in evaluate(x,f,i))
    summary(pd.DataFrame(rows),'pilot')


def confirmation(name,season,view,draws,fixed):
    from blend_paths import match_quantiles
    from shortlist import FRESH, candidates
    f,m = candidates('covid',season,view,FRESH['covid'])
    for k in ('dates','locations','mask','targets'):
        np.testing.assert_array_equal(f[k],fixed[k])
    np.testing.assert_array_equal(f['truth'][f['mask']],fixed['truth'][f['mask']])
    q = m['scaled_quarter']
    for i,x in enumerate(draws):
        if f['age'][i,0,0]!=0:
            continue
        assert len(x)==4096
        z = match_quantiles(x.argsort(axis=0,kind='stable'),q[:,i])
        for row in evaluate(z,f,i,confirm=True):
            yield dict(season=season,inputs=view,rate=name.split('.')[1],**row)


def rank(folder):
    d = pd.concat(pd.read_csv(folder/f'{m}-link.csv',parse_dates=['ref']) for m in TEMPLATES)
    assert set(d.model)==set(CONFIRM)
    summary(d,'confirmation')
    tests = []
    pairs = [('short_drift',k) for k in CONFIRM if k!='short_drift']+[('shared','original')]
    # Average the two scores for each issue before resampling that issue.
    for (season,view),g in d.groupby(['season','inputs']):
        group = g.groupby(['ref','model'])
        assert group.rate.nunique().eq(2).all() and group.n.nunique().eq(1).all()
        dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
        idx = pd.MultiIndex.from_product([dates,CONFIRM],names=['ref','model'])
        means = group.mean(numeric_only=True).reindex(idx)
        for metric in ['lag','lag_rise','joint_brier','adm_movement_wis','adm_direction',
                       'adm_large_brier','adm_peak_week_rps','adm_peak_wis','states_up','states_both']:
            weight = {'lag_rise':'n_either','adm_direction':'adm_rising'}.get(metric,'n')
            n = means[metric].notna().astype(int) if metric.startswith('states_') else means[weight]
            values = means[[metric]].assign(n=n).fillna(0).reset_index()
            for row in compare(values,pairs,metric,season=season,inputs=view):
                tests.append(dict(row,issues=int((n>0).sum()/len(CONFIRM))))
    pd.DataFrame(tests).to_csv(OUT/'covid-link-uncertainty.csv',index=False)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    data = pd.read_csv(OUT/'covid-link-confirmation.csv').query("inputs=='archived'")
    tests = pd.read_csv(OUT/'covid-link-uncertainty.csv').query(
        "inputs=='archived' and model=='short_drift' and baseline=='original'")
    fig,(a,b) = plt.subplots(1,2,figsize=(13.8,8.2),gridspec_kw=dict(width_ratios=[.88,1.15]))
    fig.subplots_adjust(left=.118,right=.949,top=.727,bottom=.344,wspace=.65)
    ink,teal,rust = '#25384d','#00796e','#ac4719'
    fig.text(.05,.93,'COVID-19   /   Wider ranges for state trends came at a cost',fontsize=18,weight='bold',color=ink)
    fig.text(.05,.871,'Adding uncertainty to each admission trajectory left every weekly quantile unchanged. It made the number of states rising together harder to predict.',fontsize=10.5)
    fig.text(.05,.81,'2024–25',color=teal,weight='bold')
    fig.text(.155,.81,'2025–26',color=rust,weight='bold')
    fig.text(.266,.81,'Lines on the right span results after omitting four consecutive issue weeks at a time.',fontsize=10)
    a.set_title('Observed change inside the 90% interval',fontsize=11,pad=14,weight='bold')
    a.axvline(90,color=ink,ls='--',lw=1)
    a.set_xticks([80,85,90])
    a.xaxis.set_major_formatter(PercentFormatter(100,0))
    a.set_yticks([2,1,0],['Original','ED link','ED link\n+ slope'])
    a.set(xlim=(76,96),ylim=(-.46,2.46))
    b.set_title('Change in error    /    Lower is better',fontsize=11,pad=14,weight='bold')
    b.axvline(0,color=ink,lw=1)
    b.set_xticks([-5,0,5,10,15,20])
    b.xaxis.set_major_formatter(PercentFormatter(100,0))
    keys = ['adm_movement_wis','adm_direction','adm_peak_week_rps','lag','states_up']
    b.set_yticks(range(4,-1,-1),['Change in admissions','Direction after a rise','Peak week','Gap between peaks','Number rising'])
    b.set(xlim=(-6,23),ylim=(-.5,4.5))
    for j,(s,color) in enumerate(zip(['2024-2025','2025-2026'],[teal,rust])):
        g = data[data.season==s].groupby('model').adm_movement_c90.mean()
        for y,k in enumerate(['short_drift','short','original']):
            v = 100*g[k]
            h = y+.115-.23*j
            a.barh(h,v-76,left=76,height=.175,color=color)
            a.text(v+.35,h,f'{v:.1f}%',va='center',fontsize=9,color=color)
        t = tests[tests.season==s].set_index('metric')
        for y,k in enumerate(reversed(keys)):
            r = t.loc[k]
            h = y+.13-.26*j
            b.plot([r.omit4_min,r.omit4_max],[h,h],color=color,lw=1.7)
            b.scatter(r.change_pct,h,color=color,s=25,zorder=3)
            b.text(max(r.omit4_max,r.change_pct)+.72,h,f'{r.change_pct:+.1f}%',va='center',fontsize=9,color=color)
    for ax in [a,b]:
        ax.tick_params(length=0,pad=6,labelsize=9.3)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',color='#e2e8ec',lw=.7)
        ax.set_axisbelow(True)
    fig.text(.05,.269,
        'Change compares the last two weeks with the first two. The ED link uses a draw’s ED fluctuations within each pair of weeks to adjust admission ranks. The slope adds\n'
        'a random trend with half its variance shared nationally. The right panel compares both adjustments together with the original. Change and number rising use WIS.\n'
        'Direction, peak week and the gap between admission and ED peaks use ranked probability scores. Rising requires at least 10% and five additional admissions.\n'
        'We scored 1,632 and 2,142 four-week state/DC windows from 32 and 42 archived Wednesdays with current admissions, leaving other gaps missing. Each replay held out\n'
        'one season from 2022–23 through 2025–26. The national GRU used simulated preliminary histories and revised admissions and ED labels. We matched its 4,096 draws\n'
        'to 75% fixed neural and 25% scaled tree admission quantiles and a lead-dependent ED blend. Results average two learning rates on previously studied seasons.',
        va='top',fontsize=9.3,color=ink,linespacing=1.47)
    fig.savefig(OUT/'covid-link.png',dpi=165)


if __name__=='__main__':
    pilot()

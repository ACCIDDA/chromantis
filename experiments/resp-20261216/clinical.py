"""Audit the Wednesday vintage of reported state-level flu clinical lab counts."""
from pathlib import Path

import numpy as np
import pandas as pd

from chromantis.dataset.cv import season
from chromantis.dataset.extract import end_of_label_day

ROOT = Path('data/raw/delphi_fluview_clinical/snapshots')
SOURCE = ROOT/'20261216T190501.887230Z'
OUT = Path('output/resp-20261216')
CACHE = Path('data/experiments/rp16-clinical')
SIGNALS = ['positive_a','positive_b','total_specimens','pct_positive']


def releases(folder, signal, states):
    df = pd.read_csv(folder/f'signal={signal}/geo_type=state/archive.csv.gz')
    df['state'] = df.geo_value.str.upper()
    df = df[df.state.isin(states) & (df.age_group=='all') & (df.fill_method=='source')].copy()
    df['ref'] = pd.to_datetime(df.reference_time)
    df['release'] = end_of_label_day(pd.to_datetime(df.report_time,utc=True).dt.tz_localize(None))
    assert df.ref.dt.day_of_week.eq(5).all() and (df.value>=0).all()
    # Some rows are dated before the reference week ended. Do not use these.
    bad = df.release < df.ref
    if folder==SOURCE and bad.any():
        print(signal,'excluded',df.loc[bad].groupby('reference_time').size().to_dict())
    valid = df.loc[~bad,['ref','state','release','value']].sort_values('release')
    assert not valid.duplicated(['ref','state','release']).any()
    return valid


def read_asof(folder, queries, states):
    out = {}
    for name in SIGNALS:
        r = releases(folder,name,states)
        result = pd.merge_asof(queries,r,left_on='cutoff',right_on='release',by=['state','ref'])
        assert (result.release.isna() | (result.release<=result.cutoff)).all()
        out[name] = result.value
    return pd.DataFrame(out)


def main():
    with np.load('data/processed/panel-coverage.npz') as panel:
        states = panel['locations'][panel['locations']!='US']
    issues = pd.date_range('2022-08-03','2026-12-16',freq='W-WED')
    # Use Wednesday 23:00 Eastern even in weeks where the Hub deadline moved later.
    deadlines = (issues+pd.Timedelta(hours=23)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None)
    q = pd.MultiIndex.from_product([issues,range(12),states],names=['issue','lag','state']).to_frame(index=False)
    q['ref'] = q.issue-pd.to_timedelta(4+7*q.lag,unit='D')
    q['cutoff'] = q.issue.map(dict(zip(issues,deadlines))).astype('datetime64[ns]')
    lab = read_asof(SOURCE,q,states)
    for folder,day in [('20261127T032002.806750Z','2026-11-25'),('20261202T215437.884568Z','2026-12-02'),
                       ('20261209T212843.079193Z','2026-12-09')]:
        use = q.issue<=day
        old = read_asof(ROOT/folder,q[use],states)
        matches = np.isclose(old.values,lab[use].values,equal_nan=True)
        print('Cross-snapshot differences through',day,(~matches).sum(0))
    total = lab.positive_a+lab.positive_b
    p = total/lab.total_specimens.where(lab.total_specimens>0)
    good = ((100*p-lab.pct_positive).abs()<=.0051) & p.between(0,1)
    print('Inconsistent or missing percent among count pairs',int((p.notna() & ~good).sum()),'of',p.notna().sum())
    q['positivity'] = p.where(good)
    q['a_share'] = (lab.positive_a/total.where(total>0)).where(good)
    q['tests'] = lab.total_specimens.where(good)
    shape = (len(issues),12,len(states))
    references = q.ref.to_numpy().reshape(shape)[:,::-1,0]
    assert (references[:,-1]+np.timedelta64(4,'D')==issues.to_numpy()).all()
    assert (np.diff(references,axis=1)==np.timedelta64(7,'D')).all()
    arrays = {key:q[key].to_numpy().reshape(shape)[:,::-1].copy() for key in ['positivity','a_share','tests']}
    arrays['change'] = np.full(shape,np.nan)
    arrays['change'][:,1:] = np.diff(arrays['positivity'],axis=1)
    CACHE.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(CACHE/'wednesday.npz',issues=issues.to_numpy(),cutoffs=deadlines.to_numpy(),
                        states=states,reference=references,**arrays)
    rows = []
    for j,day in enumerate(issues):
        for age in range(4):
            row = dict(season=season(day.date()+pd.Timedelta(days=3)),issue=day.date(),age=age,n=len(states))
            row.update({k:np.isfinite(a[j,-1-age]).sum() for k,a in arrays.items()})
            row['both'] = np.isfinite(arrays['change'][j,-1-age]+arrays['a_share'][j,-1-age]).sum()
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/'flu-clinical-availability.csv',index=False)
    print(d.groupby(['season','age'])[['positivity','change','a_share','both']].mean().round(1).to_string())
    plot(d)


def plot(d):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig,ax = plt.subplots(figsize=(10,4.6))
    fig.subplots_adjust(left=.08,right=.96,bottom=.27,top=.74)
    for age,color in [(0,'#9b4520'),(1,'#116666'),(2,'#6189b2')]:
        g = d[d.age==age]
        ax.plot(g.issue,g.both,lw=1.6,color=color,label=f'{4+7*age} days before issue')
    ax.set_ylim(-2,51)
    ax.set_ylabel('States and DC, out of 51')
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.legend(loc='lower left',ncol=3,bbox_to_anchor=(0,1),frameon=False)
    fig.text(.065,.91,'Flu clinical labs  /  Where were both signals available on Wednesday?',fontsize=15,weight='bold')
    fig.text(.065,.12,'Each line counts states with both the share of positive tests attributed to A and a one-week change in positivity.\nWeek endings are relative to Wednesday at 11 pm Eastern. Only reports timestamped by then in the December 16 Delphi\narchive are included. No later values fill missing reports. New York excluding NYC does not represent the full state.',
             fontsize=9,va='center',linespacing=1.4)
    fig.savefig(OUT/'flu-clinical-availability.png',dpi=160)


if __name__=='__main__':
    main()

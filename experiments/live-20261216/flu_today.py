"""December 16 weekly flu forecasts. Render the same comparison for the US and all 51 jurisdictions."""
import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd

from flu_pair import pair
from score import ROOT, LEVELS

parser=argparse.ArgumentParser()
parser.add_argument('--early',action='store_true')
early=parser.parse_args().early
root = ROOT/'early' if early else ROOT
folder = root/'comparison'
folder.mkdir(parents=True,exist_ok=True)
ref,day='2026-12-19','2026-12-16'
file=ref+'-ACCIDDA-Chromantis.csv'
hub=Path('production/hubs/FluSight-forecast-hub')
locs=pd.read_csv(hub/'auxiliary-data/locations.csv',dtype=str).set_index('location')
targets=['wk inc flu hosp','wk inc flu prop ed visits']
models=['b7','flusight','holidays','equal']
labels=['Earlier B7','Calendar-free','Holiday model','50/50 blend']
colors=['#416ba1','#8a579c','#c3581f','#007768']
ink,sub,rule='#142c40','#486375','#d6e1e6'
dates=pd.date_range(ref,periods=4,freq='7D')
observed=pd.date_range(end='2026-12-12',periods=6,freq='7D')
allow=lambda s:(s.get('required') or [])+(s.get('optional') or [])
tasks=[t for r in json.loads((hub/'hub-config/tasks.json').read_text())['rounds'] for t in r['model_tasks'] if ref in allow(t['task_ids']['reference_date'])]
meta={}
for target in targets:
    task,=[t for t in tasks if target in allow(t['task_ids']['target'])]
    assert task['output_type']['quantile']['output_type_id']['required']==list(LEVELS)
    meta[target]=task['task_ids']
equal=root/'equal'/day/file
equal.parent.mkdir(exist_ok=True,parents=True)
pair(ref,day,root).to_csv(equal,index=False)
frames=[]
for model in models:
    path=root/model/day/file
    a=pd.read_csv(path,dtype={'location':str})
    assert len(a)==52*2*4*23 and a.output_type.eq('quantile').all() and a.reference_date.eq(ref).all()
    assert set(a.location)==set(locs.index)-{'72'}
    assert set(a.target)==set(targets)
    assert (pd.to_datetime(a.target_end_date)==pd.Timestamp(ref)+pd.to_timedelta(7*a.horizon,unit='D')).all()
    for target,g in a.groupby('target'):
        assert set(g.location)<=set(allow(meta[target]['location']))
        assert set(g.horizon)=={0,1,2,3}<=set(allow(meta[target]['horizon']))
        assert g.value.ge(0).all() and (g.value.mod(1).eq(0).all() if target==targets[0] else g.value.le(.25).all())
    q=a.pivot(index=['location','target','target_end_date'],columns='output_type_id',values='value')[LEVELS]
    assert len(q)==416 and np.isfinite(q).all().all() and (np.diff(q,axis=1)>=0).all()
    frames.append(q.assign(model=model).reset_index())
q=pd.concat(frames).set_index(['location','target','model','target_end_date']).sort_index()
q.columns=[f'q{float(v):g}' for v in q.columns]
q.reset_index().assign(state=lambda t:t.location.map(locs.abbreviation)).to_csv(folder/'all-quantiles.csv',index=False)
q.columns=LEVELS
history={}
for t,s in zip(targets,['hospital-admissions','ed-visits-prop']):
    d=pd.read_csv(hub/f'target-data/target-{s}.csv',dtype={'location':str})
    assert d.date.max()=='2026-12-12'
    history[t]=d.pivot(index='date',columns='location',values='value').reindex(observed.strftime('%Y-%m-%d'))

ids=['US']+list(locs.loc[sorted(set(q.index.get_level_values(0))-{'US'})].sort_values('location_name').index)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','text.color':ink})
def text(x,y,s,size=10,c=ink,b=False,align='left'):
    fig.text(x,y,s,ha=align,va='center',fontsize=size,color=c,fontweight='bold' if b else 'normal')
def rect(x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,ec='none',zorder=-2))
def fmt(v,count):
    return f'{int(v):,}' if count else f'{v:.2f}%'
images=[]
with PdfPages(folder/'flu-by-location.pdf') as pdf:
    for num,loc in enumerate(ids,1):
        fig=plt.figure(figsize=(14.8,8.9))
        name='United States' if loc=='US' else locs.at[loc,'location_name']
        text(.041,.96,'CHROMANTIS    /    WEEKLY FLU FORECAST                                     DECEMBER 16, 2026',10,colors[3],True)
        text(.958,.96,f'DRAFT     •     {num:02d} / 52',10,sub,True,'right')
        text(.04,.907,name+'   /   Four-week outlook',23,ink,True)
        text(.041,.858,'Black shows reported values. Colored lines show forecast medians. Shading shows the 50/50 blend’s 90% interval. Dates are week endings.',11,sub)
        rect(.041,.829,.918,.0015,rule)
        for j,t in enumerate(targets):
            count=j==0
            top=.79-.338*j
            mult=1 if count else 100
            obs=history[t][loc]*mult
            z=q.loc[(loc,t)]*mult
            mix=z.loc['equal']
            title='Hospital admissions' if count else 'Flu share of emergency visits'
            text(.041,top,title,14,ink,True)
            last=obs.last_valid_index()
            text(.452,top,('Last reported   '+pd.Timestamp(last).strftime('%b %d')+'    '+fmt(obs.loc[last],count)) if last else 'No recent reports',10,sub,True,'right')
            ax=fig.add_axes([.084,top-.252,.368,.214])
            x=np.arange(6,10)
            ax.axvspan(5.5,9.4,color='#f1f6f6',zorder=0)
            ax.axvline(5.5,lw=.9,ls='--',color='#a2b8c1')
            ax.fill_between(x,mix[.05].to_numpy(),mix[.95].to_numpy(),color='#acdcd3',alpha=.54,lw=0)
            ax.plot(range(6),obs.to_numpy(),color=ink,marker='o',lw=2.2,ms=4.4)
            for i,model in enumerate(models):
                ax.plot(x,z.loc[model][.5],color=colors[i],marker=['s','^','D','o'][i],ms=4.8 if i==3 else 4,
                        lw=2.65 if i==3 else 1.65,ls=['--',':','-.','-'][i])
            ax.set_xticks(range(10),observed.append(dates).strftime('%b %d'),fontsize=8)
            ax.set_xlim(-.15,9.25)
            ax.set_ylim(0,max(mix[.95].max(),obs.fillna(0).max(),z[.5].max(),.01)*1.12)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=count))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_,count=count:f'{v:,.0f}' if count else f'{v:g}%'))
            ax.grid(axis='y',color=rule,lw=.55)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5,colors=sub,labelsize=8.3)
            ax.set_axisbelow(True)
            text(.484,top,'Median and 90% interval',10,sub,True)
            for c,dt in enumerate(dates):
                text(.656+.084*c,top,dt.strftime('%b %d'),10,sub,True,'center')
            for i,model in enumerate(models):
                y=top-.056-.063*i
                if i==3:rect(.477,y-.032,.481,.062,'#e5f5f1')
                elif i<2:rect(.481,y-.032,.477,.0009,rule)
                rect(.484,y-.013,.003,.026,colors[i])
                text(.494,y,labels[i],10,colors[i],True)
                for c,(_,d) in enumerate(z.loc[model].iterrows()):
                    xp=.656+.084*c
                    text(xp,y+.010,fmt(d[.5],count),11,colors[i],True,'center')
                    text(xp,y-.012,fmt(d[.05],count)+'–'+fmt(d[.95],count),8.2,sub,False,'center')
        rect(.041,.142,.918,.0015,rule)
        text(.041,.115,'50/50 averages each quantile from the October B7 refit and the new holiday model. Calendar-free is the model behind last week’s filing, before manual adjustments.',9.6,ink)
        text(.041,.089,'The models trained on 2022–23 through 2025–26 admissions and ED shares with simulated reporting errors. All learned future values. The holiday model also learned revised recent weeks.',9.1,sub)
        text(.041,.064,'These are new predictions from saved fits using December 16 reports. B7 also uses Kinsa and includes a model pretrained on historical ILI. The latest reports can be revised.',9.1,sub)
        note='December 12 ED share is missing for Florida and South Carolina.' if loc not in ('12','45') else 'December 12 ED share is missing here. The model reads the missing-data indicator.'
        text(.041,.036,('FluSight weekly CSV snapshot. ' if early else 'Operational panel. ')+note+'   US forecasts are estimated separately from state forecasts.',9,sub)
        pdf.savefig(fig)
        if loc=='US':fig.savefig(folder/'US-flu.png',dpi=150)
        stream=BytesIO()
        fig.savefig(stream,format='svg')
        images.append((name,b64encode(stream.getvalue()).decode()))
        plt.close(fig)
with (folder/'flu-comparison.html').open('w') as out:
    out.write("""<!doctype html><html lang="en"><meta charset="utf-8"><title>Flu forecasts • Dec 16</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{margin:0;background:#e9eff2;font:16px system-ui;color:#192e42}header{display:flex;position:sticky;top:0;align-items:center;justify-content:center;gap:14px;padding:12px;background:#132f40;color:white}select,button{background:white;color:#122f40;border:none;border-radius:5px;font:inherit;padding:7px 12px}button{cursor:pointer}img{width:100%;display:block;max-width:1540px;margin:auto}main{overflow:auto}@media(max-width:900px){img{min-width:970px}header{gap:6px}label{display:none}}</style>
<header><label for="loc">Location</label><button id="prev" aria-label="Previous location">←</button><select id="loc">""")
    for i,(name,_) in enumerate(images):
        out.write(f'<option value="{i}">{name}</option>')
    out.write('</select><button id="next" aria-label="Next location">→</button></header><main><img id="chart" alt="Admissions and flu ED share forecasts with 90% intervals"></main><script>const charts=')
    out.write(json.dumps([x for _,x in images]))
    out.write(""";const sel=document.querySelector('#loc');function show(i){sel.selectedIndex=(i+charts.length)%charts.length;document.querySelector('#chart').src='data:image/svg+xml;base64,'+charts[sel.selectedIndex]}sel.onchange=()=>show(sel.selectedIndex);document.querySelector('#prev').onclick=()=>show(sel.selectedIndex-1);document.querySelector('#next').onclick=()=>show(sel.selectedIndex+1);show(0)</script></html>""")
with ZipFile(folder/'flu-weekly-drafts.zip','w',ZIP_DEFLATED) as zf:
    for k in models:
        zf.write(root/k/day/file,f'{k}/{file}')
    zf.write(folder/'all-quantiles.csv','all-quantiles.csv')
print(folder,len(images),len(q))

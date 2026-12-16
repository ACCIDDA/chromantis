"""One-page scorecard for comparisons with the user's actual weekly filings."""
from matched import S
import pandas as pd
from html import escape

scores=pd.read_csv(S/'submission-and-fit.csv')
weeks=pd.read_csv(S/'submission-by-week.csv')
loss=pd.read_csv(S/'optimizer-loss.csv')
labels={'submitted':'Your submissions','flusight':'Calendar-free ensemble','b7':'B7 ensemble',
        'covid':'Six-model ensemble','rsv':'Four-model ensemble','holidays':'Holiday network',
        'shifted':'Shifted-date network','national':'National GRU','neighbors':'Neighbor GRU',
        'submitted+new':'50/50 · filed + new','current+new':'50/50 · current + new','b7+new':'50/50 · B7 + holiday'}
cases=[
    ('flusight','Flu','Oct 14 – Dec 9','The current model is the calendar-free ensemble used before manual edits. B7 is the earlier three-model ensemble. Two B7 components use Kinsa and one was pretrained on ILI. The new model uses exact dates and holidays.',
        ['submitted','b7','flusight','holidays','shifted','b7+new','current+new','submitted+new']),
    ('rsv','RSV','Oct 14 – Dec 9','The current four-model ensemble combines sampled and direct quantile networks. The new recurrent model reads nearby states and season summaries. Admission labels start Nov 2, 2024.',
        ['submitted','rsv','neighbors','current+new','submitted+new']),
    ('covid','COVID-19','Nov 4 – Dec 9','The current ensemble mixes six networks. The new recurrent model uses national trends. Six filings were available. The separate nine-issue comparison below uses the current model as its baseline.',
        ['submitted','covid','national','current+new','submitted+new'])]
html=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chromantis · Matched forecast scores</title><style>
body{background:#f3f6f8;color:#17344b;font:15px/1.5 system-ui;margin:0}main{max-width:1240px;margin:auto;padding:28px 3vw}
h1{font-size:clamp(24px,3vw,38px);letter-spacing:-.03em;margin:4px 0 10px}h2{font-size:22px;margin:0}p{max-width:1050px;margin:6px 0 14px}
small,.note{color:#4f6476;font-size:13px}section,details{background:white;border:1px solid #dce5eb;border-radius:10px;padding:18px 22px;margin:17px 0;break-inside:avoid}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #e6edf1}th{font-size:12px;color:#425d71;background:#f1f5f8}
td:first-child,th:first-child{text-align:left}tr:hover{background:#f4f8fa}tr.best{background:#e4f5ef}td.neg{color:#006b53;font-weight:650}td.pos{color:#ab4220}
button{font:inherit;cursor:pointer;border:1px solid #b9cbd4;background:white;color:#144760;padding:7px 17px;border-radius:20px;margin:4px 6px 0 0}
button.on{background:#163f59;color:white}summary{font-weight:650;cursor:pointer}.scroll{overflow:auto}
@media print{main{padding:0}section{padding:9px}th,td{padding:4px;font-size:11px}button{display:none}}
</style><main><small>CHROMANTIS &nbsp; / &nbsp; DECEMBER 16, 2026</small>
<h1>What would have beaten the submitted forecasts?</h1>
<p>2026–27 forecasts for horizons 0–3, scored through December 12. Each comparison uses identical locations, reference dates, horizons and observed outcomes. Lower weighted interval score (WIS) is better. Negative changes favor the model in that row.</p>
<p class="note">Each 50/50 averages matching quantiles and rounds admissions to the nearest integer. “Filed + new” includes that week's actual edits and is a retrospective check. “Current + new” uses the same two frozen models every week. Shading marks the lowest admissions WIS.</p>
<button class="on" onclick="pick('states',this)">States and DC</button><button onclick="pick('US',this)">United States</button>''']
def change(v):
    return '<td class="'+('neg' if v<0 else 'pos' if v>0 else '')+'">'+(f'{v:+.1f}%' if v else '—')+'</td>'
for area in ['states','US']:
    html.append(f'<div id="{area}" '+('hidden' if area=='US' else '')+'>')
    for hub,title,window,desc,order in cases+[('covid','COVID-19 · all nine issues','Oct 14 – Dec 9','Changes are relative to the six-model ensemble. There were no filings on the first three dates.', ['covid','national','current+new'])]:
        period='as filed' if 'submitted' in order else 'nine issues'
        fit='training seasons six' if hub=='covid' and period=='as filed' else 'training seasons'
        data=scores[(scores.hub==hub)&(scores.area==area)]
        def select(per,target):
            return data[(data.period==per)&data.target.str.endswith(target)].set_index('model')
        hosp,ed,fit_h,fit_e=[select(p,t) for p,t in [(period,'hosp'),(period,'visits'),(fit,'hosp'),(fit,'visits')]]
        w=weeks[(weeks.hub==hub)&(weeks.period==period)&(weeks.area==area)&weeks.target.str.endswith('hosp')].copy()
        w['sum']=w.wis*w.tasks
        recent=w.pivot(index='reference_date',columns='model',values='sum').tail(3).sum()
        html.append(f'<section><h2>{title}</h2><small>{window} &nbsp; · &nbsp; {hosp.issues.iloc[0]} issues &nbsp; · &nbsp; {hosp.n.iloc[0]:,} admissions and {ed.n.iloc[0]:,} ED predictions</small><p>{desc}</p>')
        html.append('<div class="scroll"><table><tr><th>Model</th><th>Admissions<br>WIS</th><th>Change</th><th>Log WIS<br>admissions</th><th>ED WIS<br>pct. points</th><th>ED change</th><th>Latest 3<br>admissions Δ</th><th>Wins<br>by issue</th><th>Fit WIS<br>admissions</th><th>Fit WIS<br>ED</th></tr>')
        for k in order:
            h,e=hosp.loc[k],ed.loc[k]
            best='best' if h.wis==hosp.wis.min() else ''
            n='—' if k==h.baseline else f'{h.wins}/{h.issues}'
            html.append(f'<tr class="{best}"><td>{labels[k]}</td><td>{h.wis:,.2f}</td>'+change(h.change)+f'<td>{h.logwis:.4f}</td><td>{e.wis:.4f}</td>'+change(e.change)+change(100*(recent[k]/recent[h.baseline]-1))+f'<td>{n}</td>')
            html.append((f'<td>{fit_h.loc[k].wis:,.2f}</td><td>{fit_e.loc[k].wis:.4f}</td>' if k in fit_h.index else '<td>—</td><td>—</td>')+'</tr>')
        html.append('</table></div><p class="note">Latest three issues were Nov 25, Dec 2 and Dec 9. Later issues have fewer observed horizons. Wins count weeks with lower admissions WIS than the baseline.</p></section>')
    html.append('</div>')
html.append('''<section><h2>What “fit” measures</h2>
<p>The networks trained on 2022–23 through 2025–26 histories with simulated preliminary reports and learned revised future admissions and ED shares. The 16-fit challengers also predicted four revised recent weeks. Each model retains its own reporting corrections. RSV admission labels begin in November 2024.</p>
<p>Fit WIS reuses the saved models on corresponding fall weeks in their training seasons, shifting each issue back by 52 weeks per year and matching the available horizons. Inputs are historical reports from each fitting panel, with revised values where reports were absent. All models are scored against the same revised outcomes from the challenger's fitting panel. ED WIS is in percentage points.</p>
<p>These are in-sample diagnostics. A dash indicates that the actual filings or manual edits have no single fitted equivalent. Some 2026–27 dates influenced model or blend selection. Performance on future weeks remains uncertain.</p></section>
<details><summary>Training loss recorded by the optimizer · 701 fits</summary>
<p>Mean last-epoch loss across seeds for each component's final refit. These objectives use different weights, scales, auxiliary labels and distribution losses. Their magnitudes cannot rank the recipes. Blends are formed after training.</p><div class="scroll"><table>
<tr><th>Model</th><th>Component</th><th>Fits</th><th>Median epochs</th><th>Mean loss</th><th>Seed SD</th></tr>''')
for row in loss.itertuples():
    html.append(f'<tr><td>{labels[row.model]}</td><td>{escape(row.recipe)}</td><td>{row.fits}</td><td>{row.median_epoch:g}</td><td>{row.mean_last_loss:.5f}</td><td>{row.sd:.5f}</td></tr>')
html.append('''</table></div></details></main>
<script>function pick(k,b){for(let id of ['states','US'])document.getElementById(id).hidden=id!==k;for(let e of document.querySelectorAll('button'))e.classList.toggle('on',e===b)}</script></html>''')
(S/'submission-and-fit.html').write_text('\n'.join(html))

"""Separate actual absent COVID counts from withholding counts on otherwise current Wednesdays."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from chromantis.experiment import fit
from fall import OUT
from frozen_reports import replay, subset
from issue_uncertainty import compare
from refit import path_scores, sampled_quantiles, weekly
from trajectory import draw_bank, files


def hidden(root,job,season,test):
    p = fit.Problem.load(root/'problem.json')
    scenario = fit.Scenario.from_string(job['scenario'])
    meta = json.loads((root/'experiment.json').read_text())
    assert fit.sha256(meta['dataset'])==meta['dataset_sha256']
    ep = fit.cv.score_episodes(fit.load(meta['dataset']),replace(p,evaluation_inputs='archived'),
                               scenario,season,'covid')
    lookup = {e['target_dates'][0]:e for e in fit.forecast_labels(p,scenario,ep)}
    eps = [fit.hide_reports(lookup[str(t)],'outage') for t in test['dates'][:,0]]
    assert all(e['input_names']==tuple(test['targets']) and not e['values'][:,0].any() for e in eps)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        paths = []
        for run,seed in zip(files(job,season,'reported',root),job['seeds']):
            replay(run.parents[1],scenario,p,season,seed,{'admissions':eps},folder)
            paths.append(folder/'admissions'/str(seed)/'forecasts.npz')
        return draw_bank(paths,test,'hidden')


def collect(root,job,season,fixed,x):
    dest = root/'trajectories'
    name = job['name']
    age = fixed['age'][:,0,fixed['locations']!='US']
    assert (age==age[:,:1]).all()
    scores,issues,paths = [],[],[]
    for label,take in [('absent',age[:,0]<0),('current',age[:,0]==0),('hidden',age[:,0]==0)]:
        if not take.any():
            continue
        test = subset({k:fixed[k] for k in ('age','dates','locations','targets','mask','truth')},take)
        if label=='hidden':
            test['age'][:,0] = -1
            bank = hidden(root,job,season,test)
            member = np.random.default_rng(968).choice(bank.shape[1],128,replace=False)
            np.savez_compressed(dest/f'{name}-{season}-hidden.npz',samples=bank[:,member],member=member,
                                seeds=job['seeds'],**test)
        else:
            bank = x[take]
        info = dict(model=name,season=season,inputs=label)
        rows,refs = weekly(sampled_quantiles(bank),test,info)
        scores.extend(rows)
        issues.extend(refs)
        z = path_scores(bank,test,info)
        by = z.assign(area=np.where(z.location=='US','US','states')).groupby(['ref','target','area'])
        paths.append(by.mean(numeric_only=True).assign(**info,n=by.size()).reset_index())
        del bank
    for key,frame in [('weekly',pd.DataFrame(scores)),('issues',pd.concat(issues)),('paths',pd.concat(paths))]:
        frame.to_csv(dest/f'{name}-{season}-anchor-{key}.csv',index=False)


def sensitivity(frame,metrics,pairs):
    for (s,v,t),g in frame.groupby(['season','inputs','target']):
        # Average the two learning-rate scores, then compare on identical weeks and locations.
        g = g.assign(model=g.model.str.split('.',n=1).str[-1],ref=pd.to_datetime(g.ref))
        by = g.groupby(['ref','model'])
        assert by.size().eq(2).all() and by.n.nunique().eq(1).all()
        vals = by[['n',*metrics]].mean()
        dates = pd.date_range(g.ref.min(),g.ref.max(),freq='7D')
        full = pd.MultiIndex.from_product([dates,g.model.unique()],names=['ref','model'])
        assert len(vals)==g.ref.nunique()*g.model.nunique()
        calendar = vals.reindex(full,fill_value=0).reset_index()
        for metric in metrics:
            if vals[metric].isna().all():
                continue
            yield from compare(calendar,pairs,metric,season=s,inputs=v,target=t,scored_issues=g.ref.nunique())


def rank(dest,names,seasons):
    pairs = [(f'{arm}.{anchor}',f'{arm}.default') for arm in ('counts','both','scaled')
             for anchor in ('scale','ed')]
    pairs += [('counts.default','plain'),('counts.scale','plain'),('counts.ed','plain'),
              ('counts.scale','both.scale'),('scaled.scale','counts.scale')]
    changes = []
    for key in ('weekly','issues','paths'):
        frame = pd.concat(pd.read_csv(dest/f'{m}-{s}-anchor-{key}.csv') for m in names for s in seasons)
        index = ['group'] if key=='weekly' else ['ref','area'] if key=='paths' else ['ref']
        by = frame.groupby(['season','inputs','target',*index])
        assert by.n.nunique().eq(1).all() and by.model.nunique().eq(len(names)).all()
        frame.to_csv(OUT/f'covid-anchor-{key}.csv',index=False)
        if key=='issues':
            changes.extend(sensitivity(frame,['wis','logwis'],pairs))
        if key=='paths':
            changes.extend(sensitivity(frame[frame.area=='states'],['peak_week_rps','peak_wis','reversal_brier'],pairs))
    pd.DataFrame(changes).to_csv(OUT/'covid-anchor-paired-changes.csv',index=False)

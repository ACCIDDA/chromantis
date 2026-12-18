"""Chronological flu fits and a January comparison using only their own trajectories.

No B7, tree or holiday adjustments enter these weekly distributions. Historical
revised labels are still the panel's current estimates. The seasons are ordered,
but the exercise cannot reproduce the exact panel available before each winter.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromantis.dataset import build, cv
from chromantis.dataset.reporting_error import ReportingErrors
from chromantis.experiment.planner import read_jobs
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from christmas import PANEL, P, saturday
from fall import OUT
from flu_january import signals, adjust
from issue_uncertainty import compare
from refit import weekly, sampled_quantiles, path_scores
from strict import archived_rises, reference
from trajectory import files, draw_bank

PANEL_FORWARD = Path('data/processed/flu-forward-20261216.npz')
PRIOR = Path('data/experiments/rp16-flu-gap-confirm')


def prepare():
    digest = sha256(PANEL)
    assert digest==json.loads((PRIOR/'experiment.json').read_text())['dataset_sha256']
    panel = build.load(PANEL)
    old = panel['issuance_dates'] < np.datetime64('2024-08-01')
    c = list(panel['target_names']).index(P.targets[1])
    assert P.targets[1]=='nssp_flu_proportion'
    # Leave evaluation archives and every revised training label intact.
    panel['asof_targets'][old,:,:,c] = np.nan
    meta = json.loads(str(panel['metadata']))
    meta.update(source_sha256=digest,omitted='Flu ED reports issued before 2024-08-01 at the FluSight deadline')
    panel['metadata'] = np.array(json.dumps(meta))
    build.save(panel,PANEL_FORWARD)
    del panel
    orig,copy = build.load(PANEL),build.load(PANEL_FORWARD)
    np.testing.assert_array_equal(orig['targets'],copy['targets'])
    np.testing.assert_array_equal(orig['asof_targets'][~old],copy['asof_targets'][~old])
    assert np.isnan(copy['asof_targets'][old,:,:,c]).all()
    study = json.loads(Path(__file__).with_name('rp16-flu-forward.json').read_text())
    model = Scenario.from_string(study['candidates']['base.weekly.rare'])
    for s in P.folds:
        roles = cv.week_roles(copy['dates'],P,model,s)
        assert copy['dates'][roles=='score'].min()>copy['issuance_dates'][old].max()
        keep = np.isin(roles,['fit','validation'])
        assert copy['dates'][keep].max()<copy['dates'][roles=='score'].min()
        for m in (roles=='fit',keep):
            bank = ReportingErrors(copy,P,model,s,m)
            assert max(bank.donors)<str(copy['dates'][roles=='score'].min())
            print(s,bank.donor_season,len(bank.donors),'eligible reporting windows')


def collect(root,job):
    name = job['name']
    old = next(j for j in read_jobs(PRIOR) if j['name']==name)
    assert job['seeds']==old['seeds'] and len(job['seeds'])==8
    assert Scenario.from_string(job['scenario'])==replace(Scenario.from_string(old['scenario']),
                                                         training_window='recent2',correction_ed=False)
    folder = root/'paired'/name
    weeks,paths,summary = [],[],[]
    ids = np.random.default_rng(968).choice(4096,128,replace=False)
    for season in P.folds:
        with np.load(reference('flu',season)) as z:
            f = {k:z[k] for k in ('dates','truth','mask','targets','locations','age')}
        f['past'] = archived_rises('flu',season,f)
        ix = np.flatnonzero(np.isin(f['dates'][:,0],saturday(season[:4])+7*np.arange(5)))
        assert len(ix)==5 and f['mask'][ix].all()
        g = {k:v[ix] if k not in ('targets','locations') else v for k,v in f.items()}
        reports = signals(g,season)
        for study,model,window in ((root,job,'preceding_two'),(PRIOR,old,'other_three')):
            saved = files(model,season,'archived',study)
            expected = cv.training_seasons(P,Scenario.from_string(model['scenario']),season)
            for file in files(model,season,'reported',study):
                manifest = json.loads((file.parents[1]/'manifest.json').read_text())
                assert set(manifest['fold']['training_seasons'])==set(expected)
                assert manifest['held_out_season']==season
            for correction in ('raw','corrected'):
                source = saved if correction=='corrected' else [p.parents[1]/p.name for p in saved]
                x = draw_bank(source,f,'archived')
                info = dict(window=window,correction=correction,season=season,name=name)
                r,_ = weekly(sampled_quantiles(x),f,info)
                summary.extend(r)
                subset = x[ix]
                del x
                examples = {}
                for choice,scale in [('unchanged',0.),('half',.5),('full',1.)]:
                    draws = adjust(subset.swapaxes(0,1),g,season,reports,strength=scale,
                                   smooth=True,lag=1).swapaxes(0,1)
                    np.testing.assert_array_equal(draws[:,:,0],subset[:,:,0])
                    if scale==0:
                        np.testing.assert_array_equal(draws,subset)
                    if window=='preceding_two' and correction=='corrected':
                        examples[choice] = draws[:,ids]
                    meta = dict(**info,model=choice)
                    _,w = weekly(sampled_quantiles(draws),g,meta)
                    weeks.extend(w)
                    paths.append(path_scores(draws,g,meta))
                    del draws
                if examples:
                    np.savez_compressed(folder/f'january-{season}.npz',member=ids,seeds=job['seeds'],**examples,**g)
    pd.DataFrame(summary).to_csv(folder/'native.csv',index=False)
    pd.concat(weeks).to_csv(folder/'jan-issues.csv',index=False)
    pd.concat(paths).to_csv(folder/'jan-paths.csv.gz',index=False)


def rank(root,jobs):
    def gather(file):
        return pd.concat(pd.read_csv(root/'paired'/j['name']/file) for j in jobs)
    gather('native.csv').to_csv(OUT/'flu-forward-native.csv',index=False)
    d = gather('jan-paths.csv.gz')
    keys = ['name','window','correction','season','target','model','ref']
    by = d.assign(area=np.where(d.location=='US','US','states')).groupby(keys+['area'])
    assert set(by.size())=={1,51}
    by.mean(numeric_only=True).assign(n=by.size(),n_rising=by.rising.sum()).to_csv(OUT/'flu-forward-paths.csv')
    w = gather('jan-issues.csv')
    w.to_csv(OUT/'flu-forward-issues.csv',index=False)
    w['arm'] = w.name.str.split('.').str[-1]
    tests = []
    for (arm,window,correction,season,target),data in w.groupby(['arm',*keys[1:5]]):
        by = data.groupby(['ref','model'])
        assert by.size().eq(2).all() and data.n.eq(51*4).all() and data.ref.nunique()==5
        means = by[['n','wis','logwis']].mean().reset_index()
        means['ref'] = pd.to_datetime(means.ref)
        for metric in ('wis','logwis'):
            if means[metric].notna().all():
                pairs = [('half','unchanged'),('full','unchanged')]
                tests.extend(compare(means,pairs,metric,arm=arm,window=window,correction=correction,
                                     season=season,target=target))
    pd.DataFrame(tests).to_csv(OUT/'flu-forward-check.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1]=='prepare'
    prepare()

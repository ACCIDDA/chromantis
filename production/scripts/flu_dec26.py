"""December 26 sensitivity analysis. Run with PYTHONPATH=src .venv/bin/python production/scripts/flu_dec26.py."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import clone
import torch

from chromantis.dataset import cv
from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import episodes
from chromantis.experiment.fit import real_pairs
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem
from chromantis.production.export import export
from chromantis.production.forecast import forecast_checkpoint, read_release
from chromantis.production.weekly import FLU_RELEASES, flu_weekly, KEYS, LEVELS
from resp_round import check, weekly_peaks, types

ROOT = Path('production/output/live-20261223')
OUT = ROOT/'flu-sensitivity'
HUB = Path('production/hubs/FluSight-forecast-hub')
PANEL = Path('data/operational-20261223/processed/panel-coverage.npz')
REF = '2026-12-26'
FILE = REF+'-ACCIDDA-Chromantis.csv'
B7, HOLIDAY, NEW = FLU_RELEASES
PROBLEM = Problem.load('problems/us-flu-production-coverage.json')


def correction():
    release = read_release(f'production/releases/{NEW}.json')
    folder = Path(next(iter(release['recipes'].values()))[0]['checkpoint'])
    meta = json.loads((folder/'manifest.json').read_text())
    assert sha256(meta['dataset']) == meta['dataset_sha256']
    sc = Scenario.from_string(meta['scenario'])
    train = load(meta['dataset'])
    keep = np.isin(cv.week_roles(train['dates'],PROBLEM,sc,'2026-2027'),['fit','validation'])
    pairs = real_pairs(train,PROBLEM,sc,'2026-2027',keep)
    original = pickle.loads((folder/'nowcaster.pkl').read_bytes())
    assert original.channels == [0,1] and original.training_seasons == ['2025-2026']
    # Reproduce the tree independently, retaining the source of each training label.
    rows, design, has_signal = [], [], []
    for e,y in pairs:
        x,floor = original.design(e,1)
        for age in (0,1):
            i = -1-age
            for j in np.where(y['available'][i,1])[0]:
                v,truth = e['values'][i,1,j], y['values'][i,1,j]
                r = np.log((truth+floor[j])/(v+floor[j]))
                rows.append([e['issuance'],e['context_dates'][i],age,e['locations'][j],100*v,100*truth,r])
                design.append(x[age,j])
                has_signal.append((e['values'][:,1,j]>0).any())
    df = pd.DataFrame(rows,columns=['issuance','week','age','location','reported_pct','mature_pct','log_revision'])
    df['all_zero'] = ~np.array(has_signal)
    df.to_csv(OUT/'tree-labels.csv',index=False)
    X, y = np.stack(design), df.log_revision.to_numpy()
    base = original.models[1]
    np.testing.assert_allclose(base.predict(X),clone(base).fit(X,y).predict(X),rtol=0,atol=1e-12)
    methods = {key:deepcopy(original) for key in ['reported','original','exclude_zero_histories','absolute_error']}
    methods['reported'].strength = 0
    methods['exclude_zero_histories'].models[1] = clone(base).fit(X[has_signal],y[has_signal])
    methods['absolute_error'].models[1] = clone(base).set_params(loss='absolute_error').fit(X,y)
    panel = for_hub(load(PANEL),'flusight')
    eps = episodes(panel,PROBLEM,PROBLEM.targets,sc.lookback,'archived',require_labels=False)
    ed = list(panel['target_names']).index('nssp_flu_proportion')
    rows = []
    for e in eps:
        if e['context_dates'][-1]<'2026-08-01':
            continue
        w = list(panel['issuance_dates'].astype(str)).index(e['issuance'])
        for key,model in methods.items():
            pred = model.apply(e)['values']
            for age in (0,1):
                i = -1-age
                d = e['context_dates'][i]
                if d<'2026-08-01':
                    continue
                t = list(panel['dates'].astype(str)).index(d)
                for j in np.where(e['available'][i,1])[0]:
                    def later(k):
                        if w+k<len(panel['issuance_dates']):
                            return 100*panel['asof_targets'][w+k,t,j,ed]
                    rows.append([e['issuance'],d,age,e['locations'][j],key,100*pred[i,1,j],later(1),later(4)])
    audit = pd.DataFrame(rows,columns=['issue','week','age','location','method','estimate','after1','after4'])
    audit.to_csv(OUT/'revisions.csv',index=False)
    print(audit.query("issue=='2026-12-23' and location=='US'").to_string(index=False))
    print(audit.assign(US=audit.location=='US',mae=(audit.estimate-audit.after4).abs())
          .groupby(['US','method','age']).mae.agg(['mean','count']))
    return methods['absolute_error'].models[1], X, base.predict(X)


def replay(name,tree,X,expected,tmp):
    release = read_release(f'production/releases/{name}.json')
    members = {}
    for recipe,group in release['recipes'].items():
        members[recipe] = []
        for item in group:
            src = Path(item['checkpoint'])
            dest = tmp/name/recipe/src.parent.parent.name
            dest.mkdir(parents=True)
            for f in ['manifest.json','model.pt']:
                (dest/f).symlink_to((src/f).resolve())
            model = pickle.loads((src/'nowcaster.pkl').read_bytes())
            np.testing.assert_allclose(model.models[1].predict(X),expected,atol=1e-10)
            model.models[1] = tree
            (dest/'nowcaster.pkl').write_bytes(pickle.dumps(model))
            forecast_checkpoint(dest,PROBLEM,PANEL,'2026-12-23',dest,expected_sha256=item['sha256'])
            members[recipe].append(dest)
    return members,release


def weekly(path):
    f = pd.read_csv(path,dtype=types,float_precision='round_trip')
    return f[f.target.str.startswith('wk inc')].reset_index(drop=True)


def blend(a,b,weight):
    assert a[KEYS].equals(b[KEYS])
    w = np.take(weight,a.horizon.astype(int))
    out = a.assign(value=(1-w)*a.value+w*b.value)
    hosp = out.target.eq('wk inc flu hosp')
    out.loc[hosp,'value'] = np.floor(out.loc[hosp,'value']+.5)
    return out


def export_hedge(submitted, previous):
    # The reviewed December change starts from the rounded submission.
    # Reweighting the unrounded components would change some counts by one.
    hedged = blend(submitted, previous, [.5, 0, 0, 0])
    save_forecast(hedged, OUT/'hedged')


def save_forecast(weekly_rows, folder):
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        (tmp/'peak').symlink_to((ROOT/'peak').resolve())
        peaks = weekly_peaks(tmp,REF,weekly_rows,HUB)
        copyfile(next((tmp/'review/flusight').glob('*.pdf')),folder/'peak.pdf')
    combined = pd.concat([weekly_rows,peaks],ignore_index=True)
    combined.horizon = combined.horizon.astype('Int64')
    combined.to_csv(folder/FILE,index=False)
    check(pd.read_csv(folder/FILE,dtype=types,float_precision='round_trip'),'flusight',HUB,REF)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    params = correction()
    draft = weekly(ROOT/'review/flusight'/FILE)
    old = weekly(ROOT/'flusight-previous.csv')
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        members,release = replay(HOLIDAY,*params,tmp)
        holiday = export(release,members,HUB,tmp/'holiday')
        members,release = replay(NEW,*params,tmp)
        aligned,prev = flu_weekly(ROOT/B7/FILE,holiday,members,HUB)
        for d in [aligned,prev]:
            d['horizon'] = d.horizon.astype('Int64')
        # Same eight seeds at each learning rate as in the draft. Use the draws
        # themselves, with no December shift carried to the three January weeks.
        raw = []
        fips = pd.read_csv(HUB/'auxiliary-data/locations.csv',dtype=str).set_index('abbreviation').location
        for group in members.values():
            pieces = []
            for member in group:
                with np.load(member/'forecasts.npz') as f:
                    pieces.append(f['samples'][0])
                    locs = fips.loc[f['locations']].tolist()
            samples = np.concatenate(pieces)
            samples[:,:,0] = np.floor(samples[:,:,0].clip(min=0)+.5)
            samples[:,:,1] = samples[:,:,1].clip(0,.25)
            q = np.quantile(samples,LEVELS,axis=0)
            q[:,:,0] = np.floor(q[:,:,0]+.5)
            ix = pd.MultiIndex.from_product([['wk inc flu hosp','wk inc flu prop ed visits'],
                                             range(4),locs,LEVELS],names=KEYS)
            values = pd.Series(q.transpose(2,1,3,0).ravel(),index=ix)
            keys = draft.assign(output_type_id=draft.output_type_id.astype(float)).set_index(KEYS).index
            raw.append(draft.assign(value=values.loc[keys].to_numpy()))
        network = blend(*raw,[.5]*4)
    hedge = [0,.25,.5,.75]
    candidate = blend(network,prev,[.50,.50,.65,.75])
    choices = dict(draft=draft,previous=old,hedge_only=blend(draft,old,hedge),
                   robust_previous=prev,robust_aligned=aligned,robust_network=network,
                   robust_hedge=blend(aligned,prev,hedge),candidate=candidate)
    for key,d in choices.items():
        assert d[KEYS].equals(draft[KEYS]) and len(d)==9568
        print(key,d[(d.location=='US')&(d.output_type_id=='0.5')].value.to_numpy())
    pd.concat(choices,names=['method']).reset_index(level=0).to_csv(OUT/'weekly.csv',index=False)
    save_forecast(candidate, OUT)
    export_hedge(candidate, prev)


if __name__=='__main__':
    main()

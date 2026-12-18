"""Replay the December comparison checkpoints on the original panels without filling gaps."""
from contextlib import chdir
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fall import OUT
from seasons import CACHE, PAIRS, PROBLEM, read_model, sources, summarize

DEST = Path('data/experiments/rp16-strict')
CASES = [(d,s) for d in PAIRS for s in PROBLEM.folds]


def reference(disease,season,view='archived'):
    # November RSV fits drew simulated reporting errors only from fitting seasons.
    folder = DEST/'rv-s-r01' if disease=='rsv' else DEST
    return folder/view/f'{disease}-{season}.npz'


def archived_rises(disease,s,fixed):
    # Identify a rise using the original reports, including in the revised-fill replay.
    history = DEST.with_name('rp16-flu-delays')/'rises'/f'{s}-archived-base'/'examples.npz' if disease=='flu' else (
        DEST.with_name('rp16-resp-trees-confirm')/f'{disease}-{s}'/'archived-paths.npz')
    with np.load(history) as saved:
        for k in ('dates','targets','locations','mask','age'):
            np.testing.assert_array_equal(saved[k],fixed[k])
        return saved['past']


def original(run):
    return Path(str(run).replace('/replay-reported/', '/'))


def replay_path(run):
    root = run.parents[2]
    if root.name == 'rp11-increments-repeat':
        return root/'replay-archived'/run.relative_to(root)
    return DEST/'members'/root.name/run.relative_to(root)


def jobs():
    # Keep the same order even after some replays complete. The holiday model already has both folds.
    return [f.parents[2] for models in PAIRS.values() for model in models if model != 'holidays'
            for f in sources(model, PROBLEM.folds[0])]


def check(before, after):
    with np.load(before/'forecasts.npz') as a, np.load(after/'forecasts.npz') as b:
        ix = np.searchsorted(a['context_end'], b['context_end'])
        for key in ('locations','input_names','target_names'):
            np.testing.assert_array_equal(a[key], b[key])
        for key in ('context_end','target_dates','mask','truth'):
            np.testing.assert_array_equal(a[key][ix], b[key])
        deadlines = [k for k in a if k.startswith('forecast_cutoff_utc_')]
        assert deadlines
        for k in deadlines:
            np.testing.assert_array_equal(a[k][ix], b[k])
            hub = k.removeprefix('forecast_cutoff_utc_')
            for prefix in ('','covariates_'):
                filled, available = prefix+'filled_'+hub, prefix+'available_'+hub
                if available in a:
                    assert not b[filled].any()
                    np.testing.assert_array_equal(a[available][ix] & ~a[filled][ix], b[available])


def replay_member(run):
    from chromantis.experiment.fit import replay
    attempt = original(run).resolve()
    root = attempt.parents[2]
    dataset = json.loads((root/'experiment.json').read_text())['dataset']
    for season in PROBLEM.folds:
        fold = f'eval_{season}'
        dest = (replay_path(run)/fold).resolve()
        if not (dest/'manifest.json').exists():
            # The older November fits recorded problem paths relative to their own checkout.
            with chdir(root.parents[2]):
                replay(attempt/fold, dest, 'archived', dataset, 'cpu', resume=True)
        check(run/fold, dest)
        print(run,season,'verified',flush=True)


def combine_case(disease, season):
    key = f'{disease}-{season}.npz'
    with np.load(CACHE/key) as base:
        paths = {}
        common = base['dates'][:,0]
        for model in PAIRS[disease]:
            paths[model] = []
            for f in sources(model,season):
                run = f.parents[2]
                path = replay_path(run)/f.relative_to(run)
                if model=='holidays':
                    check(f.parents[1],path.parents[1])
                with np.load(path) as a:
                    common = np.intersect1d(common,a['target_dates'][:,0].astype('datetime64[D]'))
                paths[model].append(path)
        ix = np.searchsorted(base['dates'][:,0],common)
        print(key,'shared',len(ix),'of',len(base['dates']),flush=True)
        assert len(ix)>0
        data = {k:base[k][ix] for k in ('dates','truth','mask','age')}
        data.update({k:base[k] for k in ('locations','targets')})
        for view in ('archived','reported'):
            q = {model:read_model(files,common,data['locations'],data['targets']) if view=='archived'
                 else base[model][:,ix] for model,files in paths.items()}
            (DEST/view).mkdir(exist_ok=True,parents=True)
            np.savez_compressed(DEST/view/key,**data,**q)


def rank():
    for view in ('archived','reported'):
        rows, weeks = [], []
        for d,s in CASES:
            r,w = summarize(d,s,DEST/view)
            rows.extend(r)
            weeks.extend(w)
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f'strict-{view}.csv',index=False)
        pd.DataFrame(weeks).to_csv(OUT/f'strict-{view}-issues.csv',index=False)
        print(view, df[(df.group=='states') & df.model.isin(['w0-0','w0.5-0.5','w1-1'])].pivot(
            index=['target','season','n'],columns='model',values='wis').round(5).to_string())


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'member':
        replay_member(jobs()[int(sys.argv[2])])
    elif action == 'combine':
        combine_case(*CASES[int(sys.argv[2])])
    elif action == 'rank':
        rank()
    elif action in ('plan','status'):
        tasks = jobs()
        assert len(tasks)==len(set(tasks))
        todo = []
        for i,r in enumerate(tasks):
            for s in PROBLEM.folds:
                fold = f'eval_{s}'
                if action=='plan':
                    for k in ('model.pt','nowcaster.pkl','manifest.json'):
                        assert (original(r)/fold/k).is_file(), (r,s,k)
                if not (replay_path(r)/fold/'manifest.json').exists():
                    todo.append(i)
        print(len(tasks),'members,',len(todo),'fold replays missing')
        print(','.join(map(str,sorted(set(todo)))))
    else:
        raise ValueError(action)

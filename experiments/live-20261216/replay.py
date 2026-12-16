"""Reproduce a release on the saved Wednesday snapshots, or make a draft for Dec 16."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from chromantis.production.forecast import forecast_checkpoint, read_release
from chromantis.production.export import export
from chromantis.production.hubs import HUBS

OUT = Path('production/output/live-20261216')
OLD = dict(b7='b7-cs050', flusight='masked-a-cal0-cs050-20261202', covid='covid-blend-20261202', rsv='rsv-four-cs050')
NEW = {'holidays': ('flusight', 'Bq.exact.levels'), 'shifted': ('flusight', 'Bq.shift.levels'),
       'national': ('covid', 'own.slow-gru-national-turn.code0'),
       'neighbors': ('rsv', 'own.base-gru-neighbors-turn.code4')}


def release_for(key, preview=False):
    if key in OLD:
        return read_release(f'production/releases/{OLD[key]}.json')
    hub, recipe = NEW[key]
    flu = hub == 'flusight'
    root = Path('data/experiments') / ('live16-flu' if flu else 'live16-gru')
    study = json.loads((Path(__file__).parent / (root.name + '.json')).read_text())
    from chromantis.model.scenario import Scenario
    wanted = Scenario.from_string(study['candidates'][recipe])
    problem = 'problems/us-' + ('flu' if flu else 'respiratory-joint') + '-production-coverage.json'
    assert Problem.load(problem).hash == Problem.load(root / 'problem.json').hash
    records = {}
    for path in root.glob('*/s*/attempt-*/eval_2026-2027/manifest.json'):
        meta = json.loads(path.read_text())
        if Scenario.from_string(meta['scenario']) != wanted:
            continue
        seed = meta['seed']
        if seed in records:
            raise ValueError(f'Check duplicate seed {seed}')
        records[seed] = dict(checkpoint=str(path.parent), sha256=sha256(path.parent / 'model.pt'))
    if preview:
        records = {k:v for k,v in records.items() if k in study['seeds'][:4]}
    if sorted(records) != (study['seeds'][:4] if preview else study['seeds']):
        raise ValueError(f'{key}: available seeds {sorted(records)}')
    desc = study['description'] + ' ' + recipe + '. Simulated preliminary admission and ED histories, finalized past four and future four weeks as labels. Full tree correction at prediction.'
    spec = dict(name='live16-' + key, model_abbr='Chromantis', hub=hub, problem=problem, rule='mixture',
                view='corrected', description=desc, recipes={recipe: [records[s] for s in sorted(records)]})
    if not flu:
        spec['recipe_targets'] = {recipe: list(HUBS[hub]['targets'])}
    return spec


def predict(task):
    key, spec, recipe, entry, day, data = task
    checkpoint = Path(entry['checkpoint'])
    seed = json.loads((checkpoint / 'manifest.json').read_text())['seed']
    target = OUT / key / day / recipe / f's{seed}'
    record = target / 'operational-manifest.json'
    if record.exists():
        meta = json.loads(record.read_text())
        if meta['operational_dataset_sha256'] == sha256(data) and meta['checkpoint_sha256'] == entry['sha256']:
            return recipe, target
        raise ValueError(f'Stale output {target}')
    strength = spec.get('correction_strength', 1.)
    forecast_checkpoint(checkpoint, Problem.load(spec['problem']), data, day, target, spec['view'],
                        expected_sha256=entry['sha256'], forecast_hub=spec['hub'],
                        correction_strength=strength[recipe] if isinstance(strength, dict) else strength)
    return recipe, target


def run(key, today, plan, preview, early=False, opener=False):
    global OUT
    if early:
        if not today or key not in ('b7','flusight','holidays','shifted'):
            raise ValueError('Early snapshot only covers flu on December 16')
        OUT = OUT/'early'
    if preview and (key not in NEW or today):
        raise ValueError('Only new model backtests allow a four-seed preview')
    spec = release_for(key, preview)
    label = key + '-preview' if preview else key
    hub = spec['hub']
    dates = [date(2026, 12, 16)] if today else [date(2026, 10, 14) + timedelta(weeks=i) for i in range(9)]
    if opener:
        if today or preview or hub != 'flusight':
            raise ValueError('October 7 replay is for flu only')
        dates = [date(2026,10,7)]
    (OUT / label).mkdir(exist_ok=True, parents=True)
    (OUT / label / 'release.json').write_text(json.dumps(spec, indent=2) + '\n')
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as pool:
        for day in reversed(dates):
            folder = Path('data/live16-flu-early/processed') if early else Path(f'data/operational-{day:%Y%m%d}/processed')
            data = folder / ('panel-rsv.npz' if hub == 'rsv' else 'panel-coverage.npz')
            if key == 'b7' or (not data.exists() and day < date(2026, 11, 25)):
                data = folder / 'panel.npz'
            if opener:
                data = Path('data/operational-b6-pinned-20261007/processed/panel.npz')
                assert sha256(data)=='68962ec56c8246469bb71c416f9e2abc593d7b68469dd5f4817caf71743029cc'
            assert data.exists(), data
            jobs = [(key, spec, name, entry, str(day), data) for name, group in spec['recipes'].items() for entry in group]
            print(key, day, data, len(jobs), flush=True)
            if plan:
                continue
            members = {name: [] for name in spec['recipes']}
            for name, path in pool.map(predict, jobs):
                members[name].append(path)
            print(export(spec, members, HUBS[hub]['clone'], OUT / label / str(day), samples=today and hub != 'flusight'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key', choices=[*OLD, *NEW])
    parser.add_argument('--today', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--early', action='store_true')
    parser.add_argument('--opener', action='store_true')
    args = parser.parse_args()
    run(args.key, args.today, args.plan, args.preview, args.early, args.opener)

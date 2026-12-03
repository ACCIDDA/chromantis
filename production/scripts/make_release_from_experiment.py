"""Write a production release from the complete fits of a campaign experiment (nowcast-20261113 on Longleaf).

    python production/scripts/make_release_from_experiment.py EXPERIMENT NAME PROBLEM "DESCRIPTION" [--recipes A B ...] [--min-seeds N]
Keeps the seeds complete in every kept recipe (the mixture needs equal seed counts). Prints the release JSON."""
import argparse, csv, hashlib, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('experiment'); p.add_argument('name'); p.add_argument('problem'); p.add_argument('description')
p.add_argument('--recipes', nargs='*')
a = p.parse_args()
E = Path('/hickory/proj/jlessler/projects/tapestry-all/nowcast-20261113/data/experiments') / a.experiment
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as x:
        for b in iter(lambda: x.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
fits = {}
for r in csv.DictReader(open(E / 'runs.csv')):
    c = E / r['attempt'] / 'eval_2026-2027'
    if r['status'] == 'complete' and (c / 'model.pt').exists() and (not a.recipes or r['name'] in a.recipes):
        fits.setdefault(r['name'], {})[int(r['seed'])] = c
seeds = sorted(set.intersection(*(set(v) for v in fits.values())))
base = json.load(open('production/releases/masked-a-20261122.json'))
print(json.dumps(dict(name=a.name, model_abbr=base['model_abbr'], hub=base['hub'], problem=a.problem, rule='mixture', view='corrected',
    description=f'{a.description} Seeds complete in every recipe: {seeds} ({len(seeds)} fits per recipe).',
    training_design=f'experiments/flu-search-20261120 ({a.experiment})', checkpoints_from=f'longleaf:{E}',
    recipes={k: [dict(checkpoint=str(v[s]), sha256=sha(v[s] / 'model.pt')) for s in seeds] for k, v in fits.items()}), indent=1))

"""One release per trained flu recipe (and the two search mixtures A and B unmasked), to run each on the 2 Dec 2026 reports.

Sources: production releases b7-cs050 (B7 members, trees at half strength), bes-cs050, system2-20261007 (8 members,
trees at full strength), masked-a-20261122 (masked candidate A members), masked-a-no2223-20261202, and the unmasked
search release fits flu-s-release/2/3 (seeds 42-81; Bh.smp 42-81 from release + release3). All were trained on
2022-23..2025-26 except the no2223 ones (2023-24..2025-26). Writes JSON files to production/output/2026-12-02/candidates/releases/.
Run from the production checkout on Longleaf."""
import csv, hashlib, json
from pathlib import Path
R = Path('production/releases'); OUT = Path('production/output/2026-12-02/candidates/releases'); OUT.mkdir(parents=True, exist_ok=True)
E = Path('/hickory/proj/jlessler/projects/tapestry-all/nowcast-20261113/data/experiments')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def write(name, base, recipes):
    rel = {k: v for k, v in base.items() if k not in ('recipes', 'name')}
    rel.update(name=name, recipes=recipes)
    json.dump(rel, open(OUT / f'{name}.json', 'w'), indent=1)
for f, tag in [('b7-cs050', 'b7'), ('bes-cs050', 'bes'), ('system2-20261007', 's2'), ('masked-a-20261122', 'mA'), ('masked-a-no2223-20261202', 'mA23')]:
    base = json.load(open(R / f'{f}.json'))
    for k, v in base['recipes'].items(): write(f'{tag}.{k}', base, {k: v})
# Unmasked search release fits (coverage problem, as masked A).
base = json.load(open(R / 'masked-a-20261122.json'))
fits = {}
for exp in ['flu-s-release', 'flu-s-release2', 'flu-s-release3']:
    for r in csv.DictReader(open(E / exp / 'runs.csv')):
        c = E / exp / r['attempt'] / 'eval_2026-2027'
        if r['status'] == 'complete' and (c / 'model.pt').exists():
            fits.setdefault(r['name'], {})[int(r['seed'])] = c
recipes = {k: [dict(checkpoint=str(v[s]), sha256=sha(v[s] / 'model.pt')) for s in sorted(v)] for k, v in fits.items()}
for k, v in recipes.items(): write(f'u.{k}', base, {k: v})
def even(names):  # the mixture needs equal seed counts per recipe
    seeds = sorted(set.intersection(*(set(fits[n]) for n in names)))
    return {n: [dict(checkpoint=str(fits[n][s]), sha256=sha(fits[n][s] / 'model.pt')) for s in seeds] for n in names}
write('mix.candA-unmasked', base, even(['Bq.smp.ll1', 'ref.B', 'Ar.peak.nokinsa']))
write('mix.candB', base, even(['Bq.smp.ll1', 'Bh.smp', 'Ar.peak']))
print({k: len(v) for k, v in recipes.items()}, len(list(OUT.glob('*.json'))))

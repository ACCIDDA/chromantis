"""Seed-count study (2026-12-02, user: what number of seeds is parsimonious?): masked candidate A mixtures with N seeds per
recipe, from the existing 96-seed fold fits (seeds 44-139; main problem: 2024-25 and 2025-26 held out in turn, trained on the
other seasons of 2022-23..2025-26, archived Wednesday reports; the same fits as flu-mix-fm96). Disjoint seed draws per size.
Writes one groups file per size into experiments/flu-search-20261120/ and prints the scoring commands. Run in nowcast-20261113."""
import csv, json
from pathlib import Path
EXPS = 'flu-s-r19 flu-s-rs15 flu-s-rs16 flu-s-rs17 flu-s-rs18 flu-s-rs20'.split()
RECIPES = ['Bq.smp.ll1.nm10', 'ref.B.nm10', 'Ar.peak.nokinsa.nm10']
runs = {n: {} for n in RECIPES}
for e in EXPS:
    p = Path('data/experiments') / e / 'runs.csv'
    if not p.exists(): continue
    for r in csv.DictReader(open(p)):
        if r['name'] in runs and r['status'] == 'complete' and int(r['seed']) not in runs[r['name']]:
            runs[r['name']][int(r['seed'])] = (str(Path('data/experiments') / e / r['attempt']), r['scenario'])
common = sorted(set.intersection(*(set(v) for v in runs.values())))
print('common seeds', len(common), common[0], common[-1])
draws = {1: 4, 2: 4, 4: 4, 8: 4, 16: 4, 32: 3, 64: 1, 96: 1}
for n, k in draws.items():
    recipes, groups = {}, {}
    for d in range(k):
        seeds = common[d * n:(d + 1) * n] if n * k <= len(common) else common[:n]
        if len(seeds) < n: continue
        keys = []
        for name in RECIPES:
            key = f'{name}@{n}s{seeds[0]}'
            recipes[key] = dict(runs=[runs[name][s][0] for s in seeds], scenario=runs[name][seeds[0]][1]); keys.append(key)
        groups[f'masked A [{n} seeds from {seeds[0]}]'] = keys
    spec = dict(description=f'flu-search-20261120 seed-count study, {n} seeds per recipe', recipes=recipes, groups=groups,
                rules=['mixture'], views=['corrected'], forecast_view='corrected')
    path = Path('experiments/flu-search-20261120') / f'mix-seeds{n:03d}.json'
    path.write_text(json.dumps(spec, indent=1) + '\n')
    print(f'sbatch --job-name=flu-seeds{n:03d} scripts/covid_tree_mix.sbatch {path} data/experiments/flu-seeds{n:03d}')

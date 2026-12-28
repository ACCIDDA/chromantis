"""Freeze the matched four-season refits once all sixteen checkpoints are complete."""
import json
from pathlib import Path

from chromantis.experiment.planner import read_jobs, seed_state
from chromantis.experiment.provenance import sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

root = Path('data/experiments/flu-paths-1226')
study = json.loads(Path('production/scripts/flu-paths-study.json').read_text())
problem = Problem.load('problems/us-flu-production-coverage.json')
recipes = {}
for job in read_jobs(root):
    name = job['name']
    assert Scenario.from_string(job['scenario']) == Scenario.from_string(study['candidates'][name])
    assert list(job['seeds']) == study['seeds']
    recipes[name] = []
    for seed in job['seeds']:
        attempt, _, done = seed_state(root, job['scenario'], seed)
        if not done:
            raise ValueError(f'Incomplete {name} seed {seed}')
        folder = attempt/'eval_2026-2027'
        meta = json.loads((folder/'manifest.json').read_text())
        assert meta['problem_sha256'] == problem.hash and meta['seed'] == seed
        assert meta['held_out_season'] == '2026-2027'
        assert list(meta['fold']['training_seasons']) == [f'{y}-{y+1}' for y in range(2022,2026)]
        assert (folder/'nowcaster.pkl').is_file()
        recipes[name].append(dict(checkpoint=str(folder),sha256=sha256(folder/'model.pt')))
assert set(recipes) == set(study['candidates'])
print(json.dumps(dict(name=root.name, problem='problems/us-flu-production-coverage.json',
                      model_abbr='Chromantis', hub='flusight', rule='mixture', view='corrected',
                      description=study['description'], recipes=recipes), indent=2))

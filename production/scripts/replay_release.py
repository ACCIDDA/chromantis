"""Replay each released fit in its own process so that seeds do not share Torch's RNG."""
import json
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from chromantis.experiment.provenance import sha256
from chromantis.problem import Problem
from chromantis.production.export import export
from chromantis.production.forecast import forecast_checkpoint, read_release
from chromantis.production.hubs import HUBS


def predict(task):
    recipe, member = task
    checkpoint = Path(member['checkpoint'])
    seed = json.loads((checkpoint/'manifest.json').read_text())['seed']
    folder = out / 'forecasts' / recipe / f's{seed}'
    strength = release.get('correction_strength',1.)
    if isinstance(strength,dict):
        strength = strength[recipe]
    forecast_checkpoint(checkpoint, problem, panel, day, folder, release['view'],
                        expected_sha256=member['sha256'],forecast_hub=release['hub'], correction_strength=strength)
    return recipe, folder


if __name__ == '__main__':
    name, panel, day, root = sys.argv[1:]
    out = Path(root) / name
    release = read_release(f'production/releases/{name}.json')
    problem = Problem.load(release['problem'])
    jobs = [(k,m) for k, group in release['recipes'].items() for m in group]
    members = {k:[] for k in release['recipes']}
    print(day, name, sha256(panel), len(jobs), flush=True)
    with ProcessPoolExecutor(int(os.getenv('SLURM_CPUS_PER_TASK',4)),
                             mp_context=multiprocessing.get_context('fork')) as pool:
        for k, folder in pool.map(predict, jobs):
            members[k].append(folder)
    print(export(release,members,HUBS[release['hub']]['clone'],out,samples=release['hub']!='flusight'))

"""Equal-size calendar mixtures from completed fits. Run on a CPU with OPENBLAS_NUM_THREADS=1."""
import json
from pathlib import Path
import sys
import numpy as np

from summarize import Problem, read_jobs, seed_state, tasks, metrics
from chromantis.evaluation.ensembles import combine, view_file

FAMILIES = ('Ar', 'B', 'Bq')
SINGLES = ('none', 'shift', 'both', 'fixed', 'exact')
PAIRS = [('exact', 'none'), ('exact', 'shift'), ('fixed', 'shift'), ('fixed', 'none')]


def groups(seeds):
    if not seeds or len(seeds) % 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Need an even number of distinct seeds')
    for arm in SINGLES:
        yield arm, [(f'{family}.{arm}', s) for family in FAMILIES for s in seeds]
    # Swap halves and average scores. Pooling both halves' predictions would double the ensemble.
    for left, right in PAIRS:
        for parity in (0, 1):
            yield left + '+' + right, [(f'{family}.{(left, right)[(i + parity) % 2]}', s)
                                      for family in FAMILIES for i, s in enumerate(seeds)]


def mixture(members):
    # Reuse the production CDF mixture, in chunks to limit memory on CPU nodes.
    q = np.stack(members)
    chunks = []
    for start in range(0, q.shape[-1], 512):
        values = q[:, :, None, start:start + 512]
        chunks.append(combine([dict(channels=[0], values=values)], 0, 'mixture'))
    return np.floor(np.concatenate(chunks, axis=-1) + .5)


def main(experiment):
    root = Path('data/experiments') / experiment
    problem = Problem.load(root / 'problem.json')
    seeds = json.loads((root / 'study.json').read_text())['seeds']
    runs, support = {}, {}
    for job in read_jobs(root):
        for seed in seeds:
            attempt, record, done = seed_state(root, job['scenario'], seed)
            if not done:
                raise ValueError(f"{job['name']} seed {seed} is {record['status']}")
            runs[job['name'], seed] = attempt
    print(experiment, problem.evaluation_inputs, len(seeds) * len(FAMILIES), 'members, corrected inputs')
    print('State/DC log admission WIS. Columns: overall, peak ±14d, before, after. Lower is better.')
    total = {}
    for season in problem.folds:
        scores = {}
        for draw in range(problem.evaluation_draws):
            view = f'draw{draw}_corrected' if draw else 'corrected'
            predictions = {}
            for key, run in runs.items():
                predictions[key], y, gap = tasks(view_file(run, season, view), problem, season, support)
            for name, group in groups(seeds):
                q = mixture([predictions[k] for k in group])
                scores.setdefault(name, []).append(metrics(q, y, gap))
        print(season, 'tasks', len(y), 'near peak', (abs(gap) <= 14).sum())
        for name, values in scores.items():
            avg = np.mean(values, axis=0)
            total.setdefault(name, []).append(avg)
            print(name, avg.round(5))
    print('Equal-season mean')
    for name, values in total.items():
        print(name, np.mean(values, axis=0).round(5))


if __name__ == '__main__':
    main(*sys.argv[1:])

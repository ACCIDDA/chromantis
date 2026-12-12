"""Equal-size calendar mixtures from completed fits. Run on a CPU with OPENBLAS_NUM_THREADS=1."""
import json
from pathlib import Path
import sys
import numpy as np

from summarize import Problem, Scenario, read_jobs, seed_state, tasks, metrics, scored, LEVELS
from calibration import archived_groups, aligned_groups, load, sha256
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


def deletion_range(a, b, ref):
    # Retain all locations and horizons together when removing a contiguous
    # four-issuance window. Extremes measure sensitivity, not a confidence interval.
    dates, index = np.unique(ref, return_inverse=True)
    if len(dates) <= 4 or not np.all(np.diff(dates).astype(int) == 7):
        raise ValueError('Need consecutive weekly reference dates')
    def retained(x):
        return x.sum() - np.convolve(np.bincount(index, weights=x), np.ones(4), 'valid')
    changes = 100 * (retained(a) / retained(b) - 1)
    return np.array([changes.min(), changes.max()])


def forecasts(predictions, seeds, option, switch):
    for name, group in groups(seeds):
        if option == '--gate' and name not in ('shift', 'exact', 'exact+shift'):
            continue
        if option == '--confirm' and name not in ('none', 'shift', 'exact', 'exact+shift', 'exact+none'):
            continue
        q = mixture([predictions[k] for k in group])
        yield name, q
        if option and name == 'shift':
            shifted = q
        if option and name == 'exact+shift':
            yield 'adaptive', np.where(switch[None], shifted, q)


def jackknife(rows):
    # Paired delete-two blocks preserve the alternating assignment of seeds to calendar arms.
    scores = np.stack(rows)
    n = len(scores)
    return np.sqrt((n - 1) / n * ((scores - scores.mean(0)) ** 2).sum(0))


def main(experiment, option=None, forecast_view='corrected'):
    root = Path('data/experiments') / experiment
    problem = Problem.load(root / 'problem.json')
    seeds = json.loads((root / 'study.json').read_text())['seeds']
    history = None
    if option not in (None, '--gate', '--confirm') or forecast_view not in ('half', 'corrected'):
        raise ValueError('Expected EXPERIMENT [--gate|--confirm [half|corrected]]')
    if option == '--confirm' and seeds != list(range(160, 176)):
        raise ValueError('Confirmation requires all 16 prespecified seeds')
    if problem.evaluation_inputs == 'reported' or option:
        config = json.loads((root / 'experiment.json').read_text())
        if sha256(config['dataset']) != config['dataset_sha256']:
            raise ValueError('Panel differs from the one used by the experiment')
        panel = load(config['dataset'])
        if problem.evaluation_inputs == 'reported':
            history = archived_groups(panel, problem, problem.targets.index('nhsn_flu_admissions'))
    runs, support = {}, {}
    for job in read_jobs(root):
        if option == '--gate' and job['name'].split('.')[-1] not in ('shift', 'exact'):
            continue
        if job['name'] == 'Bq.shift':
            scenario = Scenario.from_string(job['scenario'])
        for seed in seeds:
            attempt, record, done = seed_state(root, job['scenario'], seed)
            if not done:
                raise ValueError(f"{job['name']} seed {seed} is {record['status']}")
            runs[job['name'], seed] = attempt
    print(experiment, problem.evaluation_inputs, len(seeds) * len(FAMILIES), 'members, view', forecast_view)
    print('State/DC log admission WIS. Columns: overall, peak ±14d, before, after. Lower is better.')
    print('Then 90% coverage overall and near peak, followed where available by rising-period WIS, '
          '90% coverage and proportion above the 95th percentile. Rising uses archived reports only.')
    print('Season rows end with the min/max percent WIS change vs shift after dropping any four '
          'consecutive reference dates. Sensitivity only, not confidence limits.')
    total, replicates = {}, {}
    for season in problem.folds:
        scores, losses, deleted = {}, {}, {}
        if option:
            from calendar_gate import unusual
            decisions = unusual(panel, problem, scenario, season)
        for draw in range(problem.evaluation_draws):
            view = f'draw{draw}_{forecast_view}' if draw else forecast_view
            predictions = {}
            for key, run in runs.items():
                predictions[key], y, gap = tasks(view_file(run, season, view), problem, season, support)
            if history is not None:
                rising = aligned_groups(history, support[season]) == 'rising'
            switch = None
            if option:
                decision = next(decisions)
                ref = support[season][1]
                switch = np.array([decision.get(d, False) for d in ref])
                print(season, draw, 'issuances', len(np.unique(ref)), 'classified',
                      len(set(ref) & decision.keys()), 'switched', np.unique(ref[switch]).astype(str).tolist())
            for name, q in forecasts(predictions, seeds, option, switch):
                out = scored(q.T, y, 'log')
                losses.setdefault(name, []).append(out.wis.to_numpy())
                values = metrics(q, y, gap) + [out.covered_90.mean(), out.covered_90[abs(gap) <= 14].mean()]
                if history is not None:
                    values += [out.wis[rising].mean(), out.covered_90[rising].mean(),
                               (y[rising] > q[list(LEVELS).index(.95), rising]).mean()]
                scores.setdefault(name, []).append(values)
            if option == '--confirm' and forecast_view == 'corrected':
                for i in range(0, len(seeds), 2):
                    remaining = seeds[:i] + seeds[i+2:]
                    for name, q in forecasts(predictions, remaining, option, switch):
                        deleted.setdefault(name, {}).setdefault(i, []).append(metrics(q, y, gap)[:2])
        print(season, 'tasks', len(y), 'near peak', (abs(gap) <= 14).sum(),
              'rising', rising.sum() if history is not None else 'unavailable')
        baseline = np.mean(losses['shift'], axis=0)
        for name, values in scores.items():
            avg = np.mean(values, axis=0)
            total.setdefault(name, []).append(avg)
            sensitivity = deletion_range(np.mean(losses[name], axis=0), baseline, support[season][1])
            print(name, avg.round(5), sensitivity.round(2))
            if deleted:
                by_block = np.array([np.mean(v, axis=0) for v in deleted[name].values()])
                replicates.setdefault(name, []).append(by_block)
    print('Equal-season mean')
    for name, values in total.items():
        print(name, np.mean(values, axis=0).round(5))
    if replicates:
        print('Overall and peak WIS differences in percent, then twice the paired seed jackknife SE. '
              'This measures training variation on the same seasons.')
        for parent in ('shift', 'none', 'exact+shift'):
            for child in ('exact+shift', 'exact+none', 'adaptive'):
                if child == parent:
                    continue
                a, b = (np.array(total[k])[:, :2] for k in (child, parent))
                x, y = (np.stack(replicates[k]) for k in (child, parent))
                for j, label in enumerate([*problem.folds, 'mean']):
                    pick = lambda v: v[j] if j < len(problem.folds) else v.mean(0)
                    delta = 100 * (pick(a) / pick(b) - 1)
                    twice = 2 * jackknife(100 * (pick(x) / pick(y) - 1))
                    print(label, child, 'vs', parent, delta.round(2), twice.round(2))


if __name__ == '__main__':
    main(*sys.argv[1:])

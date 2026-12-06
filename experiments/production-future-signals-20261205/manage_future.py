"""Plan, launch and inspect the fixed production future-signal study on Longleaf."""

import argparse
from dataclasses import asdict, replace
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from chromantis.experiment.planner import collect, completed_runs
from chromantis.experiment.provenance import save, sha256
from chromantis.model.scenario import Scenario

DIRECTORY = Path(__file__).parent
PREVIOUS = Path('experiments/production-masked-signals-20261205')
sys.path.append(str(PREVIOUS))
from manage import INPUT_HASHES, ISSUANCES, LOGS, PLANNER, PROBLEM, PROBLEM_HASH, SEASON, TRAINING_PANEL, assert_sha, read

PROTOCOL = read(DIRECTORY / 'protocol.json')
NAME = PROTOCOL['name']
RUNS = Path('data/experiments') / NAME
OLD_RUNS = RUNS.parent / PROTOCOL['reused_baseline']
OLD_OUTPUT = Path('output') / PROTOCOL['reused_baseline']
OUTPUT = Path('output') / NAME
SEEDS = list(range(PROTOCOL['seed_first'], PROTOCOL['seed_last'] + 1))
REFERENCE_ARM = 'A'
TRAIN_ARMS = [arm for arm in PROTOCOL['arms'] if arm != REFERENCE_ARM]


def candidate(base, arm):
    if arm == REFERENCE_ARM:
        return base
    treatment = PROTOCOL['arms'][arm]
    prefix = '' if base.covariate_set == 'none' else f'{base.covariate_set}+'
    added = PROTOCOL['added_covariates']
    weight = treatment['future_signal_weight']
    return replace(base, covariate_set=prefix + added, corrector_covariate_set=base.covariate_set,
                   future_signal_weight=weight, future_signal_inputs=treatment['future_signal_inputs'],
                   future_signal_covariates=added if weight else 'none')


def plan():
    for path, expected in INPUT_HASHES.items():
        assert_sha(path, expected)
    assert_sha(OLD_RUNS / 'protocol.json', PROTOCOL['reused_baseline_protocol_sha256'])
    old = read(OLD_RUNS / 'protocol.json')
    if old['seeds'] != SEEDS or old['inputs'] != INPUT_HASHES or old['evaluation_issuances'] != ISSUANCES:
        raise ValueError('Reused production study has different frozen inputs or seed grid')
    accepted = {(m['recipe'], m['seed']): m for m in read(OLD_OUTPUT / 'audit.json')['members']
                if m['condition'] == 'forecast_only'}
    previous, _ = completed_runs(OLD_RUNS, seeds=SEEDS)
    sources = {}
    candidates = {}
    for mixture, originals in old['recipe_sources'].items():
        for recipe, info in originals.items():
            base = Scenario(**info['baseline'])
            configs = {arm: candidate(base, arm).scenario_string for arm in PROTOCOL['arms']}
            members = []
            for row in previous:
                if row['name'] != f'{recipe}.forecast_only':
                    continue
                path = OLD_RUNS / row['attempt'] / f'eval_{SEASON}'
                meta = read(path / 'manifest.json')
                audit = accepted[recipe, row['seed']]
                if (meta['seed'], meta['scenario'], meta['problem_sha256'], meta['dataset_sha256']) != (
                    row['seed'], configs[REFERENCE_ARM], PROBLEM_HASH, INPUT_HASHES[TRAINING_PANEL]
                ):
                    raise ValueError(f'{path} does not match the exact October recipe or input panel')
                assert_sha(path / 'model.pt', audit['model_sha256'])
                assert_sha(path / 'nowcaster.pkl', audit['corrector_sha256'])
                members.append(dict(seed=row['seed'], checkpoint=str(path), model_sha256=audit['model_sha256'],
                                    corrector_sha256=audit['corrector_sha256'],
                                    manifest_sha256=sha256(path / 'manifest.json'),
                                    raw_inputs_sha256=audit['raw_inputs_sha256'],
                                    corrected_inputs_sha256=audit['corrected_inputs_sha256']))
            if sorted(m['seed'] for m in members) != SEEDS:
                raise ValueError(f'{recipe} is missing saved production controls')
            sources[recipe] = dict(mixture=mixture, scenarios=configs, baseline_members=members,
                                   baseline_config=asdict(base))
            candidates.update({f'{recipe}.{arm}': configs[arm] for arm in TRAIN_ARMS})

    pinned = dict(protocol=PROTOCOL, inputs=INPUT_HASHES, original_problem_sha256=PROBLEM_HASH,
                  original_audit_sha256=sha256(OLD_OUTPUT / 'audit.json'), recipe_sources=sources,
                  archived_submissions=old['archived_submissions'], evaluation_issuances=ISSUANCES, seeds=SEEDS)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / 'protocol.json'
    if path.exists() and read(path) != pinned:
        raise ValueError('Existing protocol differs from the frozen study')
    if (RUNS / 'jobs.csv').exists():
        print(path)
        return
    save(path, pinned)
    proposed = RUNS / 'proposed-study.json'
    save(proposed, dict(candidates=candidates, seeds=SEEDS, description=__doc__))
    subprocess.run([*PLANNER, 'plan', '-e', NAME, '--problem', PROBLEM, '--study', str(proposed),
                    '--device', 'cuda', '--dataset', TRAINING_PANEL], check=True)


def submit(key, *args, retry=False):
    record = RUNS / f'{key}-jobid'
    if record.exists():
        previous = record.read_text().strip()
        if not retry:
            return previous
        active = subprocess.check_output(['squeue', '--me', '-h', '-o', '%F'], text=True).split()
        if previous in active:
            raise ValueError(f'{key} job {previous} is still active')
    job = subprocess.check_output(['sbatch', '--parsable', *args], text=True).strip().split(';')[0]
    if record.exists():
        record.replace(RUNS / f'{key}-{previous}-jobid')
    record.write_text(job + '\n')
    print(f'{key} Slurm job {job}', flush=True)
    return job


def launch(pilot, retry=False):
    if not (RUNS / 'jobs.csv').is_file():
        raise ValueError('Plan before launching')
    LOGS.mkdir(parents=True, exist_ok=True)
    with (RUNS / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if pilot:
            submit('pilot', f'--job-name={NAME}-pilot', '--array=0-3', '--time=03:00:00', '--mem=72G',
                   '--export=ALL,NTFY=0,LANES=5,GPUS=4', 'scripts/jlessler.sbatch', NAME,
                   '--seeds', str(SEEDS[0]), '--retry-failed', retry=retry)
            return
        code = RUNS / 'code' / 'campaign'
        code.mkdir(parents=True, exist_ok=True)
        for path in (DIRECTORY / 'manage_future.py', DIRECTORY / 'score_future.py', DIRECTORY / 'protocol.json',
                     DIRECTORY / 'score.sbatch', PREVIOUS / 'manage.py', PREVIOUS / 'score.py'):
            frozen = code / path.name
            if frozen.exists():
                assert_sha(frozen, sha256(path))
            else:
                shutil.copy2(path, frozen)
        pilot_job = (RUNS / 'pilot-jobid').read_text().strip()
        check = submit('pilot-check', f'--job-name={NAME}-pilot-check', f'--dependency=afterok:{pilot_job}',
                       '--kill-on-invalid-dep=yes', str(code / 'score.sbatch'), '--pilot-check')
        job = submit('train', f'--job-name={NAME}', '--array=0-3', '--time=16:00:00', '--mem=72G',
                     '--export=ALL,NTFY=0,LANES=6,GPUS=4', f'--dependency=afterok:{check}', '--kill-on-invalid-dep=yes',
                     'scripts/jlessler.sbatch', NAME, '--retry-failed', retry=retry)
        submit('score', f'--job-name={NAME}-score', f'--dependency=afterok:{job}', '--kill-on-invalid-dep=yes',
               str(code / 'score.sbatch'), retry=retry)


def status():
    counts = {}
    for row in collect(RUNS):
        rows = counts.setdefault(row['name'], {})
        rows[row['status']] = rows.get(row['status'], 0) + 1
    for name, rows in sorted(counts.items()):
        print(name, rows, flush=True)
    paths = sorted(RUNS.glob('*-jobid'))
    if paths:
        jobids = ','.join(p.read_text().strip() for p in paths)
        subprocess.run(['sacct', '-X', '-j', jobids, '-o', 'JobID,JobName%45,State,Elapsed,ExitCode'], check=True)


def rescore():
    # Keep the original scoring snapshot. Replay existing fits with a separately pinned scorer.
    with (RUNS / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = DIRECTORY / 'score_future.py'
        pinned = RUNS / 'code' / f'rescore-{sha256(source)[:12]}'
        pinned.mkdir(exist_ok=True)
        original = RUNS / 'code' / 'campaign'
        for path in (source, DIRECTORY / 'score.sbatch', original / 'manage_future.py',
                     original / 'protocol.json', original / 'manage.py', original / 'score.py'):
            target = pinned / path.name
            if target.exists():
                assert_sha(target, sha256(path))
            else:
                shutil.copy2(path, target)
        submit('score', f'--job-name={NAME}-rescore',
               f'--export=ALL,CHROMANTIS_FUTURE_SCORER={pinned / source.name}',
               str(pinned / 'score.sbatch'), retry=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'pilot', 'launch', 'status', 'rank', 'rescore'))
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    if args.command == 'plan':
        plan()
    elif args.command in ('pilot', 'launch'):
        launch(args.command == 'pilot', args.retry)
    elif args.command == 'status':
        status()
    elif args.command == 'rescore':
        rescore()
    else:
        import pandas as pd
        frame = pd.read_csv(OUTPUT / 'summary.csv')
        main = frame[(frame.geography == 'states_dc') & (frame.scale == 'log1p') & (frame.horizon == 'all') &
                     (frame.view == 'all')]
        print(main[['model', 'condition', 'n_tasks', 'wis']].to_string(index=False))
        print(f'Diagnostics in {OUTPUT}')


if __name__ == '__main__':
    main()

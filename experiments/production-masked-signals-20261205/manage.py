"""Plan, launch and check the paired retraining of the October FluSight production recipes."""

import argparse
from dataclasses import asdict, replace
from datetime import date, timedelta
import fcntl
import shutil
import json
from pathlib import Path
import subprocess
import sys

from chromantis.experiment.provenance import save, sha256
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem


NAME = 'flu-production-masked-signals-20261205'
DIRECTORY = Path(__file__).parent
RUNS = Path('data/experiments') / NAME
LOGS = Path('output/slurm')
PROBLEM = 'problems/us-flu-production.json'
TRAINING_PANEL = 'data/processed/panel.npz'
EVALUATION_PANEL = 'data/operational-20261202/processed/panel.npz'
PROBLEM_HASH = '312e54c3855b1c5078ea0060dd03fb053f076033d91606a57e6ac5dc9af432ee'
INPUT_HASHES = {
    TRAINING_PANEL: 'b3cb41a0a1a06541221128b9f9e6b21f1456f7836b89f9b5b364d25233de6287',
    EVALUATION_PANEL: 'fb9d91617c532964007a503dd95ccf970bb30de893a1ed3225e649b655bbaae8',
    'data/processed/historical_ili.npz': '92492dabfa718968f04c73d4bbafe37ecd20572149bccd36f2ad7e2d5f7e1b4f',
    'data/metadata/locations.csv': '80aaa24750044a837e063812a1d0a22339c8b3a92513f71a23dac613eaaa29e0',
}
RELEASES = {'B7': 'b7-20261009', 'Bes': 'bes-20261010'}
SEEDS = list(range(200, 232))
SEASON = '2026-2027'
WEIGHTS = {'forecast_only': 0., 'masked_signal': .05}
ISSUANCES = [(date(2026, 10, 7) + timedelta(weeks=i)).isoformat() for i in range(8)]
PLANNER = [sys.executable, '-m', 'chromantis.experiment.planner']


def read(path):
    return json.loads(Path(path).read_text())


def assert_sha(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'{path} differs from the frozen SHA256 {expected}')


def submission_path(issuance):
    reference = (date.fromisoformat(issuance) + timedelta(days=3)).isoformat()
    return Path('production/submissions') / reference / f'{reference}-ACCIDDA-Chromantis.csv'


def plan():
    RUNS.mkdir(parents=True, exist_ok=True)
    for path, expected in INPUT_HASHES.items():
        assert_sha(path, expected)
    if Problem.load(PROBLEM).hash != PROBLEM_HASH:
        raise ValueError('The production problem differs from the original checkpoint problem')

    candidates, recipes = {}, {}
    for model, release_name in RELEASES.items():
        path = Path('production/releases') / f'{release_name}.json'
        release = read(path)
        if (release['problem'], release['view'], release['rule'], release.get('correction_strength', 1.)) != (
            PROBLEM, 'corrected', 'mixture', 1.
        ):
            raise ValueError(f'{path} does not match the October production protocol')
        recipes[model] = {}
        for recipe, members in release['recipes'].items():
            if not isinstance(members, list) or len(members) != 10:
                raise ValueError(f'{path}: expected ten original fits for {recipe}')
            sources, configs = [], {}
            for entry in members:
                checkpoint = Path(entry['checkpoint'].replace('data/production-fits/', 'data/experiments/', 1))
                manifest = read(checkpoint / 'manifest.json')
                assert_sha(checkpoint / 'model.pt', entry['sha256'])
                if (manifest['dataset_sha256'], manifest['problem_sha256']) != (INPUT_HASHES[TRAINING_PANEL], PROBLEM_HASH):
                    raise ValueError(f'{checkpoint} differs from the original training inputs')
                if manifest.get('ili_sha256') not in (None, INPUT_HASHES['data/processed/historical_ili.npz']):
                    raise ValueError(f'{checkpoint} differs from the frozen pretraining inputs')
                configs[manifest['seed']] = manifest
                sources.append(dict(path=str(checkpoint), model_sha256=entry['sha256'],
                                    manifest_sha256=sha256(checkpoint / 'manifest.json'),
                                    seed=manifest['seed'], git_commit=manifest['git_commit']))
            if sorted(configs) != list(range(42, 52)):
                raise ValueError(f'{path}: original seeds do not match for {recipe}')
            base = Scenario.from_string(configs[42]['scenario'])
            expanded = asdict(base)
            for manifest in configs.values():
                if Scenario.from_string(manifest['scenario']) != base or any(
                    expanded.get(key) != value for key, value in manifest['config'].items()
                ):
                    raise ValueError(f'{recipe} differs from its historical configuration')
                if base.ili_training != 'none' and not manifest.get('ili_sha256'):
                    raise ValueError(f'{recipe} is missing its original pretraining provenance')
            if base.masked_signal_weight != 0 or base.corrector_examples != 'synthetic' or base.correction_strength != 1.:
                raise ValueError(f'{recipe} does not match the October production protocol')
            recipes[model][recipe] = dict(release=str(path), release_sha256=sha256(path), original_members=sources,
                                          baseline=expanded, difference={'masked_signal_weight': [0., .05]})
            for condition, weight in WEIGHTS.items():
                candidates[f'{recipe}.{condition}'] = replace(base, masked_signal_weight=weight).scenario_string

    protocol = dict(
        recipe_sources=recipes, seeds=SEEDS, inputs=INPUT_HASHES, problem=PROBLEM, problem_sha256=PROBLEM_HASH,
        training_seasons=['2022-2023', '2023-2024', '2024-2025', '2025-2026'], evaluation_season=SEASON,
        evaluation_issuances=ISSUANCES, archived_submissions={str(submission_path(day)): sha256(submission_path(day))
                                                              for day in ISSUANCES},
        evaluation_inputs='December 2 snapshot, strict FluSight-deadline archives, missing inputs stay missing',
        evaluation_truth='Observed values available in the December 2 snapshot; score on common submission tasks',
        view='corrected', correction_strength=1., evaluation_members=512, seed_offset=1000,
        ensemble='Equal weight per seed and per recipe in the predictive-distribution mixture',
        primary='State and DC log1p admissions WIS, Hub horizons 0–3, October 10–November 28 reference dates',
        diagnostics='Count admissions WIS, native US forecasts, ED share WIS, by horizon, per recipe, '
                    'WIS components, interval coverage, paired seed scores and four-week blocks',
        holdout='2026–27 was previously inspected. All recipe and scoring choices are frozen before this replay.')
    pinned = RUNS / 'protocol.json'
    if pinned.exists():
        if read(pinned) != protocol:
            raise ValueError(f'{pinned} already has a different protocol')
        print(pinned)
        if (RUNS / 'jobs.csv').is_file():
            return
    else:
        save(pinned, protocol)
    proposed = RUNS / 'proposed-study.json'
    save(proposed, dict(candidates=candidates, seeds=SEEDS, description=__doc__))
    subprocess.run([*PLANNER, 'plan', '-e', NAME, '--problem', PROBLEM, '--study', str(proposed),
                    '--device', 'cuda', '--dataset', TRAINING_PANEL], check=True)


def submit(key, *args, retry=False):
    record = RUNS / f'{key}-jobid'
    if record.exists():
        old_job = record.read_text().strip()
        if not retry:
            return old_job
        active = subprocess.check_output(['squeue', '-h', '-j', old_job, '-o', '%i'], text=True)
        if active.strip():
            raise ValueError(f'{key} job {old_job} is still active')
    job = subprocess.check_output(['sbatch', '--parsable', *args], text=True).strip().split(';')[0]
    if retry and record.exists():
        previous = RUNS / f'{key}-{record.read_text().strip()}-jobid'
        record.replace(previous)
    record.write_text(job + '\n')
    print(f'{key} Slurm job {job}', flush=True)
    return job


def launch(pilot, retry=False):
    LOGS.mkdir(parents=True, exist_ok=True)
    if not (RUNS / 'jobs.csv').is_file():
        raise ValueError('Plan before launching')
    with (RUNS / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if pilot:
            submit('pilot', f'--job-name={NAME}-pilot', '--array=0-1', '--time=03:00:00',
                   '--mem=72G', '--export=ALL,NTFY=0,LANES=4,GPUS=2',
                   'scripts/jlessler.sbatch', NAME, '--seeds', str(SEEDS[0]), '--retry-failed', retry=retry)
            return
        frozen_score = RUNS / 'code' / 'campaign'
        frozen_score.mkdir(parents=True, exist_ok=True)
        for filename in ('manage.py', 'score.py', 'score.sbatch'):
            source, destination = DIRECTORY / filename, frozen_score / filename
            if destination.exists():
                assert_sha(destination, sha256(source))
            else:
                shutil.copy2(source, destination)
        pilot_job = (RUNS / 'pilot-jobid').read_text().strip()
        check = submit('pilot-check', f'--job-name={NAME}-pilot-check', f'--dependency=afterok:{pilot_job}',
                       '--kill-on-invalid-dep=yes', str(frozen_score / 'score.sbatch'), '--pilot-check')
        dependency = (f'--dependency=afterok:{check}', '--kill-on-invalid-dep=yes')
        job = submit('train', f'--job-name={NAME}', '--array=0-3', '--time=16:00:00', '--mem=72G',
                     '--export=ALL,NTFY=0,LANES=6,GPUS=4', *dependency, 'scripts/jlessler.sbatch', NAME,
                     '--retry-failed', retry=retry)
        submit('score', f'--job-name={NAME}-score', f'--dependency=afterok:{job}', '--kill-on-invalid-dep=yes',
               str(frozen_score / 'score.sbatch'), retry=retry)


def status():
    from chromantis.experiment.planner import collect
    if not (RUNS / 'jobs.csv').is_file():
        raise ValueError('The experiment has not been planned')
    rows = collect(RUNS)
    frame = {}
    for row in rows:
        counts = frame.setdefault(row['name'], {})
        counts[row['status']] = counts.get(row['status'], 0) + 1
    for recipe, counts in sorted(frame.items()):
        print(recipe, counts, flush=True)
    ids = [p.read_text().strip() for p in sorted(RUNS.glob('*-jobid'))]
    if ids:
        subprocess.run(['sacct', '-X', '-j', ','.join(ids), '-o', 'JobID,JobName%45,State,Elapsed,ExitCode'],
                       check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'pilot', 'launch', 'status', 'rank'))
    parser.add_argument('--retry', action='store_true', help='Submit a new allocation after the previous allocation ends')
    args = parser.parse_args()
    if args.command == 'plan':
        plan()
    elif args.command in ('pilot', 'launch'):
        launch(args.command == 'pilot', args.retry)
    elif args.command == 'status':
        status()
    else:
        output = Path('output') / NAME
        metrics = output / 'summary.csv'
        if not metrics.is_file():
            raise SystemExit(f'The paired evaluation is not complete; run status. Expected {metrics}')
        import pandas as pd
        frame = pd.read_csv(metrics)
        print(frame[(frame.geography == 'states_dc') & (frame.scale == 'log1p') &
                    (frame.horizon == 'all')][['model', 'condition', 'n_tasks', 'wis']].to_string(index=False))
        print(f'Paired differences and diagnostics: {output}')


if __name__ == '__main__':
    main()

"""Plan, submit and inspect the flu experiment within the original 14 GPU-hours."""
import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from chromantis.model.scenario import Scenario


EXPERIMENT = 'flu-masked-signals-20261204'
ROOT = Path('data/experiments')
PREVIOUS = Path('experiments/shared-wave-20261203')
PROBLEM = 'problems/us-flu-forward-2025-26-archived-coverage.json'
SLURM_LOG = Path('output/slurm')
PLANNER = [sys.executable, '-m', 'chromantis.experiment.planner']
ORIGINAL_JOBS = {'11799573', '11799660', '11832222', '11849646'}
ORIGINAL_BUDGET = 14 * 60 * 60
NEW_BUDGET = (8 * 60 + 35) * 60


def plan(smoke):
    name = EXPERIMENT + ('-smoke' if smoke else '')
    folder = ROOT / name
    if (folder / 'slurm-jobid').exists():
        raise RuntimeError(f'{name} already submitted; the pinned plan is in {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    original = json.loads((PREVIOUS / 'study.json').read_text())['candidates']['sampled_separate']
    base = replace(Scenario.from_string(original), covariate_set='hosprep+clinical_lab+ilinet')
    if smoke:
        base = replace(base, epochs=2, patience=1, members=16, validation_members=32)
    candidates = {'forecast_only': base.scenario_string}
    for name_suffix, weight in [('005', .05), ('020', .2), ('050', .5)]:
        candidates[f'masked_signal_{name_suffix}'] = replace(base, masked_signal_weight=weight).scenario_string
    study = dict(candidates=candidates, seeds=[90] if smoke else list(range(90, 114)), description=(
        'All models forecast finalized future flu admissions and ED share. They train on 2022–23 through 2024–25 '
        'cross-corrected artificial preliminary target histories and scheduled hospital coverage, clinical lab '
        'positivity and ILINet histories. Evaluate on 2025–26 archive-only FluSight-deadline inputs. The '
        'training-only masked signal loss is the sole difference between candidates. The primary outcome is '
        'October through May state and DC log-admissions WIS at weeks 1–4, compared on matched seeds. '
        'Rising admissions, at-peak admissions, downturn calibration, natural-scale WIS and national results '
        'are diagnostic. The 2025–26 season was used in previous model comparisons.'))
    path = folder / 'proposed-study.json'
    path.write_text(json.dumps(study, indent=2) + '\n')
    subprocess.run([*PLANNER, 'plan', '-e', name, '--problem', PROBLEM, '--study', str(path), '--device', 'cuda'], check=True)


def accounted_seconds(jobs):
    rows = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(sorted(jobs)),
                                    '-o', 'JobIDRaw,State,ElapsedRaw,AllocTRES'], text=True).splitlines()
    terminal = {'COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL'}
    seconds = {}
    for row in rows:
        job, state, elapsed, tres = row.split('|')
        if job not in jobs or job in seconds or state.split()[0] not in terminal or 'gres/gpu=1' not in tres.split(','):
            raise RuntimeError(f'Cannot account for one terminal GPU allocation per job: {row}')
        seconds[job] = int(elapsed)
    if seconds.keys() != jobs:
        raise RuntimeError(f'Missing GPU accounting for {sorted(jobs - seconds.keys())}')
    return sum(seconds.values())


def submit(*args):
    return subprocess.check_output(['sbatch', '--parsable', *args], text=True).strip().split(';')[0]


def launch(smoke):
    name = EXPERIMENT + ('-smoke' if smoke else '')
    folder = ROOT / name
    main_folder = ROOT / EXPERIMENT
    main_folder.mkdir(parents=True, exist_ok=True)
    SLURM_LOG.mkdir(parents=True, exist_ok=True)
    with (main_folder / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = folder / 'slurm-jobid'
        if record.exists():
            job = record.read_text().strip()
            print(f'{name} already submitted as {job}', flush=True)
        else:
            if not (folder / 'jobs.csv').is_file():
                raise RuntimeError('Plan before launch')
            ledger = json.loads((ROOT / 'flu-wave-continuation.json').read_text())
            if 'closed' not in ledger or set(ledger['gpu_jobs']) != ORIGINAL_JOBS:
                raise RuntimeError('Earlier experiment is active or its allocation history changed')
            previous_used = accounted_seconds(ORIGINAL_JOBS)
            new_used = 0
            if not smoke:
                smoke_folder = ROOT / (EXPERIMENT + '-smoke')
                smoke_job = (smoke_folder / 'slurm-jobid').read_text().strip()
                new_used = accounted_seconds({smoke_job})
                tasks = json.loads((smoke_folder / 'dispatch.json').read_text())['tasks']
                candidates = json.loads((smoke_folder / 'study.json').read_text())['candidates']
                # The smoke checks every candidate on the pinned dataset and GPU.
                if len(tasks) != len(candidates) or any(set(task['seeds'].values()) != {'complete'} for task in tasks.values()):
                    raise RuntimeError('Smoke did not complete every candidate')
            available = min(ORIGINAL_BUDGET - previous_used, NEW_BUDGET) - new_used
            limit = min(15, available // 60) if smoke else available // 60
            if limit < 1:
                raise RuntimeError('No GPU time remains')
            job = submit(f'--job-name={name}', '--array=0-0', f'--time={limit}', '--no-requeue',
                         '--export=ALL,NTFY=0,LANES=4,GPUS=1', 'scripts/jlessler.sbatch', name)
            record.write_text(job + '\n')
            print(f'{name} submitted as {job}, one GPU for at most {limit} minutes; used {previous_used + new_used} GPU-seconds', flush=True)
        if not smoke and not (folder / 'score-jobid').exists():
            score = submit(f'--job-name={name}-score', f'--dependency=afterany:{job}', str(PREVIOUS / 'score.sbatch'),
                           name, '--skip-benchmark', '--matched-seeds')
            (folder / 'score-jobid').write_text(score + '\n')
            print(f'Queued CPU scoring as {score}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'smoke', 'launch', 'status', 'rank'))
    args = parser.parse_args()
    if args.command == 'plan':
        for smoke in (True, False):
            plan(smoke)
    elif args.command in ('smoke', 'launch'):
        launch(args.command == 'smoke')
    elif args.command == 'status':
        for name in (EXPERIMENT + '-smoke', EXPERIMENT):
            folder = ROOT / name
            if not (folder / 'jobs.csv').exists():
                continue
            subprocess.run([*PLANNER, 'status', '-e', name], check=True)
            ids = [(folder / path).read_text().strip() for path in ('slurm-jobid', 'score-jobid') if (folder / path).exists()]
            if ids:
                subprocess.run(['sacct', '-X', '-j', ','.join(ids), '-o', 'JobID,State,Elapsed,Timelimit,ExitCode'], check=True)
    else:
        subprocess.run([*PLANNER, 'rank', '-e', EXPERIMENT, '--allow-incomplete', '--no-report'], check=True)
        print(f'Custom diagnostics: output/{EXPERIMENT}/matched-summary.csv and turn-calibration.csv')


if __name__ == '__main__':
    main()

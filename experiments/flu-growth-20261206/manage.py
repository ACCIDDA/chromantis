"""Plan and meter the forward 2025–26 B7/Bes architecture refits."""

import argparse
from dataclasses import replace
import fcntl
from pathlib import Path
import subprocess
import sys

from chromantis.experiment.planner import collect
from chromantis.experiment.provenance import save, sha256
from chromantis.model.scenario import Scenario


CAMPAIGN = 'flu-growth-20261206'
NAME = f'{CAMPAIGN}-forward-25'
FOLDER = Path('data/experiments') / NAME
PROBLEM = 'problems/us-flu-forward-2025-26-archived-coverage.json'
PANEL = 'data/processed/panel-coverage.npz'
PANEL_SHA = '912d8c30b368e8b4f963dee8a6fc9d3339798f302b6f1e7bac3dcd0cb7cbeb97'
BASELINE = Path('data/experiments/flu-production-masked-signals-20261205/protocol.json')
BASELINE_SHA = '33f8d1852dbef83534c768aa948f737b67bc5e5f38ed79658a932b7cf8a329b0'
PLAN = [sys.executable, '-m', 'chromantis.experiment.planner']
SEEDS = list(range(200, 216))
BUDGET_MINUTES = 14 * 60


def read(path):
    import json
    return json.loads(Path(path).read_text())


def plan():
    if sha256(BASELINE) != BASELINE_SHA:
        raise ValueError('The original production recipe provenance changed')
    if sha256(PANEL) != PANEL_SHA:
        raise ValueError('The archived training panel differs from its frozen November snapshot')
    source = read(BASELINE)['recipe_sources']
    candidates = {}
    for recipes in source.values():
        for recipe, info in recipes.items():
            base = Scenario(**info['baseline'])
            candidates[recipe] = replace(base, error_reference='', error_seasons='latest').scenario_string
    FOLDER.mkdir(parents=True, exist_ok=True)
    protocol = dict(candidates=candidates, seeds=SEEDS, training=['2022-2023', '2023-2024', '2024-2025'],
                    evaluation='2025-2026', reporting_donors='Latest permitted training season, 2024–25.',
                    dataset_sha256=sha256(PANEL), original_protocol_sha256=BASELINE_SHA)
    path = FOLDER / 'proposed-study.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('A different forward study is already pinned')
    if not (FOLDER / 'jobs.csv').is_file():
        save(path, protocol)
        subprocess.run([*PLAN, 'plan', '-e', NAME, '--problem', PROBLEM, '--dataset', PANEL,
                        '--study', str(path), '--device', 'cuda'], check=True)


def submit(kind, retry=False):
    if not (FOLDER / 'jobs.csv').is_file():
        raise ValueError('Plan before submitting')
    Path('output/slurm').mkdir(parents=True, exist_ok=True)
    with (FOLDER / 'submissions.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = FOLDER / 'gpu-reservations.json'
        entries = read(ledger) if ledger.exists() else []
        old = [r for r in entries if r['stage'] == kind]
        if old:
            previous = old[-1]['job']
            if not retry:
                print(f'{kind} already submitted as {previous}')
                return
            pending = subprocess.check_output(['squeue', '-h', '-u', Path.home().name, '-o', '%A'], text=True)
            if previous in pending.split():
                raise ValueError(f'{kind} {previous} is still active')
        gpus, minutes, lanes = (1, 20, 4) if kind == 'pilot' else (2, 75, 6)
        reserved = gpus * (minutes + 2)  # Include a two-minute termination allowance per GPU.
        used = sum(r['reserved_gpu_minutes'] for r in entries)
        if used + reserved > BUDGET_MINUTES:
            raise ValueError(f'GPU time cap would be exceeded: {used} + {reserved} > {BUDGET_MINUTES} minutes')
        args = ['sbatch', '--parsable', f'--job-name={NAME}-{kind}', f'--array=0-{gpus-1}',
                f'--time={minutes}', '--mem=72G', '--no-requeue', f'--export=ALL,NTFY=0,LANES={lanes},GPUS={gpus}']
        if kind == 'train':
            pilot = [r for r in entries if r['stage'] == 'pilot']
            if not pilot:
                raise ValueError('Submit the pilot before full training')
            args.extend([f'--dependency=afterok:{pilot[-1]["job"]}', '--kill-on-invalid-dep=yes'])
        args.extend(['scripts/jlessler.sbatch', NAME, '--retry-failed'])
        if kind == 'pilot':
            args.extend(['--seeds', str(SEEDS[0])])
        job = subprocess.check_output(args, text=True).strip().split(';')[0]
        entries.append(dict(stage=kind, job=job, gpus=gpus, minutes=minutes, reserved_gpu_minutes=reserved))
        save(ledger, entries)
        print(f'{kind} job {job}; reserved in total {used + reserved}/{BUDGET_MINUTES} GPU-minutes', flush=True)


def status():
    counts = {}
    for row in collect(FOLDER):
        status_counts = counts.setdefault(row['name'], {})
        status_counts[row['status']] = status_counts.get(row['status'], 0) + 1
    for label, values in counts.items():
        print(label, values)
    path = FOLDER / 'gpu-reservations.json'
    if path.is_file():
        jobs = read(path)
        print(f'Reserved {sum(r["reserved_gpu_minutes"] for r in jobs)}/{BUDGET_MINUTES} GPU-minutes')
        subprocess.run(['sacct', '-X', '-j', ','.join(r['job'] for r in jobs),
                        '-o', 'JobID,State,Elapsed,Timelimit,ExitCode,AllocTRES'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'pilot', 'launch', 'status', 'rank'))
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    if args.command == 'plan':
        plan()
    elif args.command in ('pilot', 'launch'):
        submit('pilot' if args.command == 'pilot' else 'train', retry=args.retry)
    elif args.command == 'status':
        status()
    else:
        subprocess.run([*PLAN, 'rank', '-e', NAME, '--no-report'], check=True)


if __name__ == '__main__':
    main()

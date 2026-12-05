"""Paired forecast-only and masked-signal runs on 2024–25 and 2026–27 archives."""
import argparse
from dataclasses import replace
import fcntl
import json
import subprocess

from manage import (EXPERIMENT, ORIGINAL_BUDGET, ORIGINAL_JOBS, PLANNER, PREVIOUS, ROOT,
                    SLURM_LOG, Scenario, accounted_seconds, submit)


PREVIOUS_MASKED_JOBS = {'11868689', '11868978'}
MINUTES = {'2024-25': 125, '2026-27': 165}


def experiment(season):
    return 'flu-masked-transfer-' + season


def plan(seasons):
    original = json.loads((PREVIOUS / 'study.json').read_text())['candidates']['sampled_separate']
    base = replace(Scenario.from_string(original), covariate_set='hosprep+clinical_lab+ilinet')
    for season in seasons:
        scenario = replace(base, validation_offset=0, reporting_min_windows=5, correction_ed=False) if season == '2024-25' else base
        candidates = dict(forecast_only=scenario.scenario_string,
                          masked_signal_005=replace(scenario, masked_signal_weight=.05).scenario_string)
        name = experiment(season)
        folder = ROOT / name
        if (folder / 'slurm-jobid').exists():
            print(f'{name} already submitted; the plan in {folder} is pinned')
            continue
        folder.mkdir(parents=True, exist_ok=True)
        study = folder / 'proposed-study.json'
        archive_note = (' For 2024–25, earlier validation blocks preserve all five joint April–May 2024 '
                        'reporting-error donor windows in the inner fit. Cross-fitting corrects only admissions '
                        'because ED maturity pairs are absent after purging one correction block.' if season == '2024-25' else '')
        study.write_text(json.dumps(dict(candidates=candidates, seeds=list(range(90, 98)), description=(
            'Paired retraining using only the prior CDC seasons. Both models use artificial '
            'preliminary admissions and ED histories, plus scheduled hospital reporting, clinical lab positivity '
            'and ILINet inputs. Forecaster labels are retrospectively revised prior-season admissions and ED. '
            'Cross-fitted corrections use archived 12-week mature pairs before the held-out season. '
            f'Both models replay archived FluSight-deadline inputs for {season}; the 0.05 training-only masked '
            'signal objective is the sole model difference. The 2024–25 season helped train the earlier study. '
            'The 2026–27 evaluation uses December 2 snapshot outcomes and covers only the start of the season.' + archive_note)),
            indent=2) + '\n')
        problem = f'problems/us-flu-forward-{season}-archived-coverage.json'
        subprocess.run([*PLANNER, 'plan', '-e', name, '--problem', problem, '--study', str(study), '--device', 'cuda'], check=True)


def launch(seasons):
    SLURM_LOG.mkdir(parents=True, exist_ok=True)
    with (ROOT / EXPERIMENT / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads((ROOT / 'flu-wave-continuation.json').read_text())
        masked = {(ROOT / name / 'slurm-jobid').read_text().strip() for name in (EXPERIMENT, EXPERIMENT + '-smoke')}
        if 'closed' not in ledger or set(ledger['gpu_jobs']) != ORIGINAL_JOBS or masked != PREVIOUS_MASKED_JOBS:
            raise RuntimeError('Previous campaign accounting changed')
        used = accounted_seconds(ORIGINAL_JOBS | masked)
        if used + 60 * sum(MINUTES.values()) > ORIGINAL_BUDGET:
            raise RuntimeError('The two capped allocations exceed the 14 GPU-hour budget')
        for season in seasons:
            minutes = MINUTES[season]
            name = experiment(season)
            folder = ROOT / name
            record = folder / 'slurm-jobid'
            score_record = folder / 'score-jobid'
            if not (folder / 'jobs.csv').is_file():
                raise RuntimeError('Plan before launch')
            if record.exists():
                job = record.read_text().strip()
            else:
                job = submit(f'--job-name={name}', '--array=0-0', f'--time={minutes}', '--no-requeue',
                             '--export=ALL,NTFY=0,LANES=4,GPUS=1', 'scripts/jlessler.sbatch', name)
                record.write_text(job + '\n')
                print(f'{name} submitted as {job} for up to {minutes} minutes on one GPU', flush=True)
            if not score_record.exists():
                score = submit(f'--job-name={name}-score', f'--dependency=afterany:{job}', str(PREVIOUS / 'score.sbatch'),
                               name, '--skip-benchmark', '--matched-seeds')
                score_record.write_text(score + '\n')
                print(f'{name} CPU scoring queued as {score}', flush=True)
        print(f'{used} GPU-seconds used before transfer study; both caps total {60 * sum(MINUTES.values())} seconds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'launch', 'status', 'rank'))
    parser.add_argument('--season', choices=tuple(MINUTES))
    args = parser.parse_args()
    command = args.command
    seasons = [args.season] if args.season else list(MINUTES)
    if command in ('plan', 'launch'):
        (plan if command == 'plan' else launch)(seasons)
        return
    for season in seasons:
        name = experiment(season)
        folder = ROOT / name
        if command == 'status':
            subprocess.run([*PLANNER, 'status', '-e', name], check=True)
            ids = [(folder / path).read_text().strip() for path in ('slurm-jobid', 'score-jobid') if (folder / path).exists()]
            if ids:
                subprocess.run(['sacct', '-X', '-j', ','.join(ids), '-o', 'JobID,State,Elapsed,Timelimit,ExitCode'], check=True)
        elif (folder / 'score-jobid').exists():
            print(f'Matched diagnostics: output/{name}/matched-summary.csv and audit.json')
            subprocess.run([*PLANNER, 'rank', '-e', name, '--allow-incomplete', '--no-report'], check=False)


if __name__ == '__main__':
    main()

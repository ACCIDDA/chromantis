# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "epidatpy==0.7.0", "numpy==2.4.6", "pandas==3.1.1", "pyarrow==26.0.1",
#   "scikit-learn==1.7.2", "scipy==1.17.1", "torch==2.9.1", "tzdata",
# ]
# [tool.uv.sources]
# torch = [{ index = "cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run the 2026-27 weekly FluSight blend on a laptop with 'uv run forecast.py'."""
import argparse
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch

from chromantis.data import CATALOG, RawDataRepository
from chromantis.data.sources import DelphiV5Fetcher, HubverseFetcher, PopHiveGitFetcher
from chromantis.dataset.build import DEADLINE_ZONE, context_end, deadline, save, utc, weekly_calendar
from chromantis.dataset.cv import season
from chromantis.dataset.extract import LOCATIONS, TARGET_SOURCES, kinsa_frame, resolve, resolve_reports, revisions
from chromantis.production.export import export
from chromantis.production.forecast import forecast_release, read_release

RELEASES = ('b7-cs050', 'live16-holidays')
INPUTS = ('nhsn_flu_admissions', 'nssp_flu_proportion')
HUB = 'hub_flusight_current'
KINSA = 'pophive_kinsa_ili'


def refresh(repo):
    repo.initialize(CATALOG)
    for name in INPUTS:
        _, key, signal, _ = TARGET_SOURCES[name]
        print(f'Updating {name} from Delphi', flush=True)
        DelphiV5Fetcher().fetch(repo, CATALOG[key], signals=(signal,), geo_types=('state', 'nation'))
    print('Updating national Kinsa history from PopHIVE', flush=True)
    PopHiveGitFetcher().fetch(repo, CATALOG[KINSA])
    print('Updating FluSight reports and export settings', flush=True)
    HubverseFetcher().fetch(repo, CATALOG[HUB])


def prepare(repo, issuance, folder):
    # Both releases read only these two target histories. Two B7 recipes also use national Kinsa.
    end = context_end(issuance)
    start = date.fromisoformat(end) - timedelta(weeks=11)
    dates = weekly_calendar(start.isoformat(), end)
    cutoff = deadline(issuance, 'flusight')
    channels = tuple(TARGET_SOURCES)
    shape = (len(dates), len(LOCATIONS))
    targets = np.full((*shape, len(channels)), np.nan, dtype=np.float32)
    for name in INPUTS:
        values = resolve(revisions(name, repo.root), cutoff, dates)
        latest = np.isfinite(values[-1]).sum()
        print(f'{name} for {end}: {latest}/{len(LOCATIONS)} locations reported', flush=True)
        if not latest:
            raise SystemExit(f'No {name} for {end} by the cutoff. Check the reporting schedule and retry.')
        targets[:, :, channels.index(name)] = values
    national = resolve_reports(kinsa_frame(repo.root), cutoff, dates, ['US'], ['kinsa_ili'])[:, 0].astype(np.float32)
    reported = np.flatnonzero(np.isfinite(national[:, 0]))
    if not len(reported):
        raise SystemExit('No Kinsa observations in the 12-week input window.')
    print(f'Latest Kinsa week: {dates[reported[-1]]}', flush=True)

    # Keep the truth fallback identical to the as-of values. A later refresh must never
    # fill a missing Wednesday observation with a subsequently published revision.
    empty = np.empty((*shape, 0), dtype=np.float32)
    snapshots = {key: repo.latest(key).snapshot_id for key in ('delphi_nhsn', 'delphi_nssp', KINSA, HUB)}
    meta = dict(snapshots=snapshots, available_sources=[*INPUTS, 'kinsa_ili'],
                omitted_sources=sorted(set(channels) - set(INPUTS)))
    panel = dict(dates=np.array(dates), locations=np.array(LOCATIONS), target_names=np.array(channels),
                 targets=targets, asof_targets=targets[None], covariate_names=np.array([], dtype=str),
                 covariates=empty, asof_covariates=empty[None], covariate_national_names=np.array(['kinsa_ili']),
                 covariates_national=national, asof_covariates_national=national[None],
                 issuance_dates=np.array([issuance]), hub_names=np.array(['flusight']),
                 issuance_cutoffs_utc=np.array([[utc(cutoff)]]), metadata=json.dumps(meta))
    with tarfile.open(repo.snapshot_path(repo.latest(HUB)) / 'hub-data.tar.gz') as archive:
        for name in ('hub-config/admin.json', 'hub-config/tasks.json', 'auxiliary-data/locations.csv'):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(name).read())
    save(panel, folder / 'panel.npz')


def blend(paths, destination):
    # December 16 weekly submission: mix seeds within each release first, then
    # average matched quantiles across releases and round admission counts half up.
    def read(path):
        frame = pd.read_csv(path, dtype=str)
        values = frame.set_index(list(frame.columns.drop('value'))).value.astype(float)
        if not values.index.is_unique:
            raise ValueError(f'Duplicate FluSight tasks in {path}')
        return values
    left, right = map(read, paths)
    values = (left + right.reindex(left.index)) / 2
    if len(left) != len(right) or not np.isfinite(values).all():
        raise ValueError('The two releases produced different FluSight tasks or invalid values')
    counts = values.index.get_level_values('target') == 'wk inc flu hosp'
    values.loc[counts] = np.floor(values.loc[counts] + .5)
    temporary = destination.with_suffix('.tmp')
    values.to_csv(temporary)
    temporary.replace(destination)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issuance', type=date.fromisoformat, help='Wednesday YYYY-MM-DD (default: latest Wednesday, Eastern time)')
    parser.add_argument('--cached', action='store_true', help='Rerun using the prepared inputs for this Wednesday without downloading')
    args = parser.parse_args()
    today = datetime.now(DEADLINE_ZONE).date()
    day = args.issuance or today - timedelta(days=(today.weekday() - 2) % 7)
    if day.weekday() != 2 or day > today or season(day) != '2026-2027':
        parser.error('Choose a Wednesday in the 2026-27 season through today.')
    issuance = day.isoformat()
    print(f'FluSight issuance {issuance}, weeks ending {day + timedelta(days=3)} to {day + timedelta(days=24)}', flush=True)
    releases = [read_release(f'production/releases/{name}.json') for name in RELEASES]
    for release in releases:
        for members in release['recipes'].values():
            for member in members:
                for filename in ('manifest.json', 'nowcaster.pkl', 'model.pt'):
                    if not (Path(member['checkpoint']) / filename).is_file():
                        raise SystemExit(f'Missing {filename} for {release["name"]}. Use the unpacked weekly model ZIP.')
    root = Path('data/weekly-flu')
    folder = root / issuance
    panel = folder / 'panel.npz'
    if not args.cached:
        repo = RawDataRepository(root)
        refresh(repo)
        prepare(repo, issuance, folder)
    elif not panel.is_file():
        parser.error(f'No saved inputs for {issuance}. Run without --cached first.')
    else:
        print(f'Using cached reports for {issuance}', flush=True)
    torch.set_num_threads(1)
    out = Path('output/weekly-flu') / issuance
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for release in releases:
        print(f'Running {release["name"]}', flush=True)
        # New temporary directory on every call so a same-day refresh cannot reuse old predictions.
        with TemporaryDirectory(dir=out) as scratch:
            members = forecast_release(release, panel, issuance, Path(scratch), jobs=1)
            paths.append(export(release, members, folder, out / release['name']))
    destination = out / paths[0].name
    blend(paths, destination)
    print(f'Weekly forecast saved to {destination.resolve()}')


if __name__ == '__main__':
    main()

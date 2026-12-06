"""Diagnostic only: replay saved production models with later values for two input weeks."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import multiprocessing
import pickle
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'production-masked-signals-20261205'))
from manage import EVALUATION_PANEL, INPUT_HASHES, ISSUANCES, assert_sha, read
from score import (KEYS, LEVELS, QCOLS, archive, archived_episodes, at_tasks, input_fingerprint,
                   mixture, official_tasks, score, summary)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'production-future-signals-20261205'))
from score_future import evaluate_native, masked_episode
from chromantis.experiment.fit import ForecastSlice
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.experiment.provenance import save

SOURCE = Path('data/experiments/flu-production-future-signals-20261205/protocol.json')
OUT = Path('output/flu-growth-20261206/oracle')
HUB = Path('production/hubs/FluSight-forecast-hub/model-output')
VIEWS = ('operational', 'later_admissions', 'later_admissions_and_ed')


@lru_cache
def reference_values():
    _, panel = archive()
    return {str(day): row for row, day in enumerate(panel['dates'])}, list(panel['target_names']), panel['targets']


def replace_recent(episode, channels):
    dates, names, targets = reference_values()
    values = episode['values'].copy()
    for age, day in enumerate(episode['context_dates'][-2:], start=-2):
        for channel in channels:
            later = targets[dates[day], :, names.index(episode['input_names'][channel])]
            use = episode['available'][age, channel] & np.isfinite(later)
            values[age, channel, use] = later[use]
    return dict(episode, values=values)


def run_member(row):
    recipe, config, member = row
    torch.set_num_threads(1)
    scenario = Scenario.from_string(config)
    checkpoint = Path(member['checkpoint'])
    seed = member['seed']
    for file, field in [('model.pt', 'model_sha256'), ('nowcaster.pkl', 'corrector_sha256')]:
        assert_sha(checkpoint / file, member[field])
    raw = archived_episodes(scenario.input_set, scenario.covariate_set, scenario.lookback)
    with (checkpoint / 'nowcaster.pkl').open('rb') as stream:
        tree = pickle.load(stream)
    corrected = tree.apply_batch([masked_episode(e, 'all', ()) for e in raw])
    if input_fingerprint(corrected) != member['corrected_inputs_sha256']:
        raise ValueError(f'{checkpoint}: original inputs did not reproduce')
    model = load_model(torch.load(checkpoint / 'model.pt', map_location='cpu', weights_only=False)).eval()
    if scenario.reconstruction_labels:
        problem, _ = archive()
        model = ForecastSlice(model, problem.future_indices(scenario))
    views = (corrected, [replace_recent(e, (0,)) for e in corrected],
             [replace_recent(e, (0, 1)) for e in corrected])
    return recipe, seed, [evaluate_native(model, view, seed) for view in views]


def peer_tasks(tasks, name):
    frames = []
    for reference in sorted(tasks.reference_date.unique()):
        path = HUB / name / f'{reference}-{name}.csv'
        if not path.exists():
            continue
        frame = pd.read_csv(path, dtype={'location': str})
        frame = frame[(frame.target == 'wk inc flu hosp') & (frame.output_type == 'quantile')].copy()
        frame['horizon'] = pd.to_numeric(frame.horizon, errors='coerce')
        frame['output_type_id'] = pd.to_numeric(frame.output_type_id, errors='coerce')
        wide = frame.pivot(index=KEYS, columns='output_type_id', values='value').reindex(columns=LEVELS)
        wide.columns = QCOLS
        frames.append(wide.dropna().reset_index())
    if not frames:
        return pd.DataFrame(columns=KEYS + QCOLS)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    assert_sha(EVALUATION_PANEL, INPUT_HASHES[EVALUATION_PANEL])
    protocol = read(SOURCE)
    tasks = official_tasks(protocol)
    tasks = tasks[tasks.observed_available & tasks.target.eq('wk inc flu hosp')].reset_index(drop=True)
    sources = protocol['recipe_sources']
    runs = [(recipe, entry['scenarios']['A'], member) for recipe, entry in sources.items()
            for member in entry['baseline_members']]
    predictions = {view: {} for view in VIEWS}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for recipe, seed, arrays in pool.map(run_member, runs):
            for view, array in zip(VIEWS, arrays):
                predictions[view][recipe, view, seed] = array
    cells = [score(tasks, tasks[QCOLS].to_numpy(), 'submitted', 'operational')]
    for model in ('B7', 'Bes'):
        recipes = [r for r, entry in sources.items() if entry['mixture'] == model]
        for view, members in predictions.items():
            q = mixture(members, recipes, view, protocol['seeds'])
            cells.append(score(tasks, at_tasks(q, tasks), model, view))
    native = pd.concat(cells, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ['model', 'condition', 'geography', 'scale']
    pd.concat([summary(native, keys).assign(horizon='all'), summary(native, keys + ['horizon'])]).to_csv(
        OUT / 'revision_sensitivity.csv', index=False)
    summary(native, keys + ['reference_date', 'horizon']).to_csv(OUT / 'by_issue_horizon.csv', index=False)
    peers = [peer_tasks(tasks, name) for name in ('Google_SAI-FluEns', 'FluSight-ensemble')]
    common = tasks.drop(columns=QCOLS)
    for peer in peers:
        common = common.merge(peer[KEYS], on=KEYS, validate='one_to_one')
    if len(common):
        compared = [native.merge(common[KEYS], on=KEYS, validate='many_to_one')]
        for name, peer in zip(('Google_SAI-FluEns', 'FluSight-ensemble'), peers):
            matches = common.merge(peer, on=KEYS, validate='one_to_one')
            compared.append(score(matches, matches[QCOLS].to_numpy(), name, 'operational'))
        matched = pd.concat(compared, ignore_index=True)
        pd.concat([summary(matched, keys).assign(horizon='all'), summary(matched, keys + ['horizon'])]).to_csv(
            OUT / 'peer_scores.csv', index=False)
    save(OUT / 'audit.json', dict(fits=len(runs), observed_admission_tasks=len(tasks), common_peer_tasks=len(common),
        issue_count=len(ISSUANCES), snapshot='2026-12-02', note='Later observations may still revise. Diagnostic uses unavailable values only for two already elapsed weeks, as a sensitivity check. No model was refit.'))
    print(f'{len(runs)} production fits replayed. Scores in {OUT}', flush=True)


if __name__ == '__main__':
    main()

"""Run a released model on one Wednesday's reported data: no fitting, no future labels.

A release (`production/releases/<name>.json`) lists the exact fitted checkpoints of each
recipe, with the SHA256 of each `model.pt`:

    {"name": "b7-20261007", "model_abbr": "Chromantis", "hub": "flusight", "rule": "mixture",
     "view": "corrected", "description": "training seasons, input treatments, labels ...",
     "recipes": {"A_blocks3": [{"checkpoint": "data/production-fits/.../eval_2026-2027",
                                "sha256": "..."}, ...]}}

`forecast_checkpoint` replays one checkpoint: the saved network, input scales and
correction trees on the issuance's reported inputs (`corrected` view: newest weeks
corrected by the saved trees; `raw`: as reported), 512 sampled members, seed + 1000.
An optional release field `correction_strength` (default 1) multiplies the trees' log-correction
(0: no correction; added 4 November 2026 after the trees were found to over-correct Bes's
newest weeks against observed revisions). It may also be a {recipe: strength} map (18 November
2026): recipes trained on uncorrected histories with reconstruction labels already learn the
revisions, so correcting their inputs counts them twice.
Writes `forecasts.npz` (marginal quantiles, and the sampled trajectories of sampling recipes)
and `operational-manifest.json`.

History: scripts/forecast_b6.py and the B6/B7 replay scripts (2026-10-07), unchanged in
what they compute.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import pickle
from pathlib import Path

import torch

from chromantis.dataset.build import load, for_hub, context_end
from chromantis.dataset.episodes import episodes
from chromantis.experiment.fit import ForecastSlice
from chromantis.experiment.provenance import sha256
from chromantis.experiment.training import evaluate
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

MEMBERS = 512


def read_release(path):
    release = json.loads(Path(path).read_text())
    for key in ('name', 'model_abbr', 'hub', 'problem', 'rule', 'view', 'description', 'recipes'):
        if key not in release:
            raise ValueError(f'{path}: release lacks {key!r}')
    return release


def forecast_checkpoint(checkpoint, problem, dataset, issuance, output, view='corrected', members=MEMBERS,
                        device='cpu', expected_sha256=None, correction_strength=1.0, forecast_hub=None):
    checkpoint, output = Path(checkpoint), Path(output)
    if expected_sha256 and sha256(checkpoint / 'model.pt') != expected_sha256:
        raise ValueError(f'{checkpoint}/model.pt differs from the released checkpoint')
    metadata = json.loads((checkpoint / 'manifest.json').read_text())
    scenario = Scenario.from_string(metadata['scenario'])
    if not problem.production or metadata['held_out_season'] not in problem.folds:
        raise ValueError('Use a production fit trained through 2025-26')
    if metadata.get('problem_sha256') != problem.hash:
        raise ValueError(f'{checkpoint}: checkpoint and release use different problems')
    problem.validate_scenario(scenario)
    if scenario.correction_noise:
        raise ValueError('Operational replay does not implement noisy-history recipes')
    hubs = {h for h in problem.target_hubs if h}
    if forecast_hub is None and len(hubs) > 1:
        raise ValueError('Specify the forecast hub for a multiple-pathogen checkpoint')
    release_hub = forecast_hub or next(iter(hubs), 'flusight')
    if hubs and release_hub not in hubs:
        raise ValueError('Forecast hub absent from training targets')
    panel = for_hub(load(dataset), release_hub)
    problem.validate_panel(panel)
    panel_meta = json.loads(str(panel['metadata']))
    if panel_meta.get('omitted_sources'):
        required = set(problem.input_names(scenario.input_set))
        required.update('nwss' if n.startswith('nwss_') else n
                        for n in problem.covariate_names(scenario.covariate_set))
        missing = required - set(panel_meta['available_sources'])
        if missing:
            raise ValueError(f'Operational panel omits model inputs: {sorted(missing)}')
    if issuance not in map(str, panel['issuance_dates']):
        raise ValueError('Requested issuance absent from refreshed panel')
    # Future weeks only: a reconstruction-label model's past-week outputs are sliced off below (ForecastSlice).
    eps = episodes(panel, problem, problem.input_names(scenario.input_set), scenario.lookback, 'reported',
                   problem.covariate_names(scenario.covariate_set), horizons=problem.horizons,
                   require_labels=False)
    eps = [e for e in eps if e['issuance'] == issuance]
    if len(eps) != 1 or eps[0]['context_dates'][-1] != context_end(issuance):
        raise ValueError('Operational issuance/context alignment failed')
    if eps[0]['target_available'].any():
        raise ValueError('Operational future outcomes unexpectedly available; audit requested issuance')
    if scenario.forecast_view != view:
        raise ValueError(f'{checkpoint}: the release view {view!r} differs from the recipe forecast_view '
                         f'{scenario.forecast_view!r}, the view it was ranked in')
    if view == 'corrected':
        with (checkpoint / 'nowcaster.pkl').open('rb') as stream:
            nowcaster = pickle.load(stream)
        nowcaster.strength *= correction_strength  # scales the trees' log-correction; 0 keeps reports as published
        eps = nowcaster.apply_batch(eps)
    elif view != 'raw':
        raise ValueError('Operational views are raw or corrected (half is not implemented in production)')
    model = load_model(torch.load(checkpoint / 'model.pt', map_location='cpu', weights_only=False)).to(device)
    if scenario.reconstruction_labels:
        model = ForecastSlice(model, problem.future_indices(scenario))
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(metadata['seed'] + 1000)
    evaluate(model, eps, members, device, output, keep_samples=True)
    record = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint / 'model.pt'),
                  operational_dataset=str(Path(dataset).resolve()), operational_dataset_sha256=sha256(dataset),
                  issuance=issuance, input_view=view, correction_strength=correction_strength,
                  seed=metadata['seed'], scenario=metadata['scenario'],
                  problem=problem.reference, problem_id=problem.id, problem_sha256=problem.hash,
                  forecast_hub=release_hub, training_fold=metadata['fold'], members=members,
                  future_labels_used=False)
    (output / 'operational-manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    return output


def forecast_release(release, dataset, issuance, out, device='cpu', jobs=4):
    """Replay every checkpoint of a release into `out/<recipe>/s<seed>/`; finished members are reused."""
    problem = Problem.load(release['problem'])
    hubs = {hub for hub in problem.target_hubs if hub}
    if release['hub'] not in hubs:
        raise ValueError(f'Release hub {release["hub"]!r} does not match problem target hubs {sorted(hubs)}')
    tasks = []
    for recipe, members in release['recipes'].items():
        for member in members:
            seed = json.loads((Path(member['checkpoint']) / 'manifest.json').read_text())['seed']
            target = Path(out) / recipe / f's{seed}'
            if not (target / 'operational-manifest.json').exists():
                tasks.append((member['checkpoint'], target, member['sha256'], recipe))
    print(f'{sum(map(len, release["recipes"].values()))} members; {len(tasks)} to forecast', flush=True)
    # A number applies to every recipe; a {recipe: strength} map sets it per recipe (from 18 November 2026:
    # recipes trained on uncorrected histories already learn the revisions, so they get 0).
    strength = release.get('correction_strength', 1.0)
    run = lambda task: forecast_checkpoint(task[0], problem, dataset, issuance, task[1], release['view'],
                                           device=device, expected_sha256=task[2], forecast_hub=release['hub'],
                                           correction_strength=strength[task[3]] if isinstance(strength, dict) else strength)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(run, tasks))
    return {recipe: [Path(out) / recipe / f's{json.loads((Path(m["checkpoint"]) / "manifest.json").read_text())["seed"]}'
                     for m in members] for recipe, members in release['recipes'].items()}

"""Tensor preparation, the fitting loop and forecast evaluation. No job management (planner) or
training-history treatment (fit.py)."""
import json

import numpy as np
import torch

from chromantis.dataset.episodes import calendar
from chromantis.evaluation.quantiles import LEVELS
from chromantis.model.network import Model, fair_crps_cells, IndependentBundle
from chromantis.model.objective import loss_cell_weights, loss_scales, training_mix

EVAL_CHUNK = 32


def to_tensors(batch, device):
    values = torch.as_tensor(np.stack([e['values'] for e in batch]), device=device)
    available = torch.as_tensor(np.stack([e['available'] for e in batch]), device=device)
    y = torch.as_tensor(np.stack([e['target_values'] for e in batch]), device=device)
    y_mask = torch.as_tensor(np.stack([e['target_available'] for e in batch]), device=device)
    cal = torch.as_tensor(calendar([e['context_dates'][-1] for e in batch]), device=device)
    covariates = (torch.as_tensor(np.stack([e['covariates'] for e in batch]), device=device)
                  if 'covariates' in batch[0] else None)
    return values, available, y, y_mask, cal, covariates


def covariate_scales(batch):
    """Per-covariate/location mean and SD from observed fitting cells only."""
    c = np.stack([e['covariates'] for e in batch])
    values, available = c[..., 0, :], c[..., 1, :].astype(bool)
    support = available.sum(axis=(0, 1))
    total = np.where(available, values, 0.).sum(axis=(0, 1))
    offset = np.divide(total, support, out=np.zeros_like(total), where=support > 0)
    squared = np.where(available, (values - offset[None, None]) ** 2, 0.).sum(axis=(0, 1))
    variance = np.divide(squared, support, out=np.zeros_like(squared), where=support > 0)
    scale = np.sqrt(variance)
    scale = np.where(scale > 1e-6, scale, 1.)
    return offset.tolist(), scale.tolist(), (support > 0).tolist()


def model_options(batch, problem, scenario, pop):
    covariate_names = problem.covariate_names(scenario.covariate_set)
    first = batch[0]
    options = dict(populations=pop, location_ids=list(batch[0]['locations']), lookback=scenario.lookback,
                   width=scenario.width, latent=scenario.latent, covariate_names=list(covariate_names),
                   input_names=list(first['input_names']), input_units=list(first['input_units']),
                   input_groups=list(first['input_groups']), target_names=list(first['target_names']),
                   target_units=list(first['target_units']), target_groups=list(first['target_groups']),
                   target_input_indices=list(first['target_input_indices']),
                   **scenario.model_options())
    if scenario.future_signal_weight:
        options['future_signal_covariates'] = problem.covariate_names(scenario.future_signal_covariates)
    if scenario.spatial in ('state_attention', 'region_attention'):
        import csv
        from chromantis.dataset.extract import HHS_REGIONS
        memberships = {s: str(region) for region, states in HHS_REGIONS.items() for s in states.split()}
        with open(problem.locations) as stream:
            rows = list(csv.DictReader(stream))
        states = {row['location']: row['state_abb'] for row in rows}
        if len(states) != len(rows):
            raise ValueError('Grouped attention location metadata must be unique')
        options['location_groups'] = {
            loc: states[loc] if scenario.spatial == 'state_attention' else memberships[states[loc]]
            for loc in first['locations']}
        if any(not group for group in options['location_groups'].values()):
            raise ValueError('Grouped attention requires known state/region membership')
    if scenario.input_normalization != 'none':
        normalization = [dict(e, X=np.stack((e['values'], e['available']), axis=2)) for e in batch]
        options.update(input_scales(normalization, scenario.count_transform, scenario.ed_transform, pop,
                                    first['input_units'], scenario.input_normalization))
    if covariate_names:
        offset, scale, trained = covariate_scales(batch)
        if not scenario.network_coverage:
            # Coverage for the correction trees only: the network sees these covariates as never available.
            trained = [[False] * len(row) if str(name).startswith('hosprep') else row for name, row in zip(covariate_names, trained)]
        options.update(covariate_offset=offset, covariate_scale=scale, covariate_trained=trained)
    return options


def objective_weights(batch, problem, scenario, channels):
    weights = problem.target_weights(scenario.loss_weights)
    if not scenario.reconstruction_labels and not scenario.tail_share:
        return loss_cell_weights(batch, weights)[:, :, channels]
    # Normalize the two objectives separately, so adding reconstruction ages does
    # not silently reduce the forecast objective or change its season weights.
    result = np.zeros_like(np.stack([e['target_values'] for e in batch]))
    h = np.asarray(problem.model_horizons(scenario))
    groups = [((h > 0) & (h <= 4), 1 - scenario.tail_share), (h > 4, scenario.tail_share)] if scenario.tail_share else [(h > 0, 1.)]
    if scenario.reconstruction_labels:
        groups.append((h <= 0, scenario.joint_weight))
    for use, factor in groups:
        subset = [dict(e, Y=e['Y'][use], target_dates=tuple(np.asarray(e['target_dates'])[use])) for e in batch]
        result[:, use] = factor * loss_cell_weights(subset, weights)
    return result[:, :, channels]


def prediction_loss(model, predictions, y, mask):
    if model.config.get('direct_quantiles'):
        from chromantis.model.series import quantile_loss
        return quantile_loss(predictions, y, mask)
    return fair_crps_cells(predictions, y, mask)


def excess_score(model, predictions, truth, mask, history, visible, weeks):
    """Score future counts above a threshold fixed by the input, retaining non-exceedances."""
    truth = torch.where(mask.bool(), truth, 0.)
    if weeks:
        keep = visible[:, -weeks:].bool()
        values = torch.where(keep, history[:, -weeks:], 0.)
        floor = values.sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
        predictions = torch.maximum(predictions, floor)
        truth = torch.maximum(truth, floor)
    return prediction_loss(model, torch.log1p(predictions.clamp_min(0)), torch.log1p(truth.clamp_min(0)), mask)


def fair_crps_draws(draws, truth):
    """Fair CRPS of draws [M, ...] against truth [...] (same estimator as `fair_crps_cells`)."""
    m = draws.shape[0]
    ordered = draws.sort(0).values
    weights = (2 * torch.arange(m, device=draws.device) - m + 1).to(draws.dtype).reshape(m, *([1] * (draws.dim() - 1)))
    return (draws - truth).abs().mean(0) - (ordered * weights).sum(0) / (m * (m - 1))


def change_loss(draws, truth, present, weights, units, curvature_share=0.):
    """Fair CRPS of changes in log(1+count) or log(1+ED share / 0.001).

    In four weeks, compare every pair. In twelve weeks, compare the
    same position in each four-week block. Each endpoint splits its
    weight equally among potential partners. Skip pairs with missing labels.
    """
    if truth.shape[1]==12:
        assert not curvature_share
        week = torch.arange(12,device=draws.device)
        left = torch.cat([week[:8],week[:4]])
        right = torch.cat([week[4:],week[8:]])
        partners = 2
    else:
        assert truth.shape[1]==4
        left, right = torch.triu_indices(4, 4, offset=1, device=draws.device)
        partners = 3
    unit = truth.new_tensor([1. if u=='count' else .001 for u in units])[:,None]
    keep = present.bool()
    y = torch.log1p(torch.where(keep, truth, 0.).clamp_min(0) / unit)
    x = torch.log1p(torch.where(keep[None], draws, 0.).clamp_min(0) / unit)
    score = fair_crps_draws(x[:,:,right]-x[:,:,left], y[:,right]-y[:,left])
    pair_weight = (weights[:,left]+weights[:,right])/partners
    pairs = (pair_weight * torch.where(keep[:,left] & keep[:,right], score, 0.)).sum()
    if not curvature_share:
        return pairs
    # Split each interior week's original mass between the two overlapping triples.
    # If any of a triple's three labels is missing, its score receives no weight.
    triple_score = fair_crps_draws(x.diff(n=2,dim=2), y.diff(n=2,dim=1))
    inner = weights[:,1:3].sum(1,keepdim=True)/2
    triple_weight = weights[:,[0,3]] + inner
    complete = keep[:,:2] & keep[:,1:3] & keep[:,2:4]
    curvature = (triple_weight * torch.where(complete,triple_score,0.)).sum()
    return (1-curvature_share)*pairs + curvature_share*curvature


def movement_loss(draws, truth, present, weights, units):
    """Score the change of two-week means in each draw, excluding incomplete paths."""
    # Transform after differencing to retain the sign of the actual change.
    # Use the minimum rise thresholds, five admissions or 0.05 percentage points.
    unit = truth.new_tensor([5. if u=='count' else .0005 for u in units])[:,None]
    complete = present.bool().all(1)

    def movement(z):
        diff = z[...,2:4,:,:].mean(-3) - z[...,:2,:,:].mean(-3)
        return torch.asinh(torch.where(complete,diff,0.) / unit)

    score = fair_crps_draws(movement(draws),movement(truth))
    return (weights.sum(1) * score).sum()


def rise_loss(draws, truth, present, weights, history, visible, collective_share):
    """Score two ordered cut points per rising state and the fraction crossing each.

    Exclude the separately forecast US series. A four-week history can be
    one week late. Use only reports visible after all training masks.
    """
    seen = visible[:,-5:,:,:-1].bool()
    recent = torch.where(seen,history[:,-5:,:,:-1],0.)
    use_last = seen[:,-1:]
    x = torch.where(use_last,recent[:,1:],recent[:,:4])
    complete = torch.where(use_last,seen[:,1:],seen[:,:4]).all(1)
    start,end = x[:,:2].mean(1),x[:,2:].mean(1)
    delta = end-start
    minimum = start.new_tensor([5.,.0005])[:,None]
    eligible = complete & (delta>=torch.maximum(.1*start,minimum)) & present[...,:-1].bool().all(1)
    mass = weights[...,:-1].sum(1)*eligible
    # Use the same smooth thresholds on draws and observations. As their
    # width shrinks, individual fair CRPS approaches the fair Brier score.
    width = .25*torch.maximum(.1*end,minimum)
    def events(z):
        v = torch.where(eligible.unsqueeze(-3),z[...,:-1],0.)
        diff = v[...,2:4,:,:].mean(-3)-v[...,:2,:,:].mean(-3)
        return torch.stack((torch.sigmoid(-diff/width),torch.sigmoid((diff-delta)/width)),-1)
    pred,obs = events(draws),events(truth)
    individual = (fair_crps_draws(pred,obs).sum(-1)*mass).sum(-1)
    if not collective_share:
        return individual.sum()
    n = eligible.sum(-1)
    def fractions(z):
        return (z*eligible[...,None]).sum(-2)/n.clamp_min(1)[...,None]
    collective = fair_crps_draws(fractions(pred),fractions(obs)).sum(-1)*mass.sum(-1)
    # Keep the individual objective on issues with few states reporting a rise.
    return torch.where(n>=10,torch.lerp(individual,collective,collective_share),individual).sum()


def continuation_loss(draws, truth, present, weights):
    """Compare the highest admission count in weeks 3–4 to that in weeks 1–2.

    Use full paths only. Fair CRPS scores the signed log difference. A smooth
    continuation event (about 10% transition width) adds a squared probability
    loss with the Monte Carlo variance removed. No reconstructed week enters.
    """
    def change(x):
        y = torch.log1p(x.clamp_min(0))
        return y[..., 2:4, :].amax(-2) - y[..., :2, :].amax(-2)

    obs, pred = change(truth), change(draws)
    event = torch.sigmoid(10 * pred)
    brier = (event.mean(0) - torch.sigmoid(10 * obs)).square() - event.var(0) / len(draws)
    cells = fair_crps_draws(pred, obs) + brier
    return (weights.sum(1) * torch.where(present.bool().all(1), cells, 0)).sum()


PEAK_SHARPNESS = 10.  # soft peak week: softmax(10 x log(1 + admissions)) over the observed future weeks


def path_scores(samples, truth, mask, log_counts=True):
    """Per [episode, location]: energy score of log(1 + count), or native proportion paths, over observed weeks
    (divided by the square root of their number), and fair CRPS of the path peak size and of the soft
    peak week (position / number of weeks). samples [M, N, H, L], truth and mask [N, H, L]."""
    m, _, h, _ = samples.shape
    mask = mask.bool()
    transform = (lambda v: torch.log1p(v.clamp_min(0))) if log_counts else (lambda v: v)
    x = torch.where(mask[None], transform(samples), 0)
    y = torch.where(mask, transform(truth), 0)
    count = mask.sum(1)
    distance = (x - y[None]).pow(2).sum(2).add(1e-12).sqrt().mean(0)
    flat = x.permute(1, 3, 0, 2).reshape(-1, m, h)
    spread = torch.cdist(flat, flat).sum((1, 2)).reshape(distance.shape) / (m * (m - 1))
    energy = (distance - spread / 2) / count.clamp_min(1).sqrt()
    peak = fair_crps_draws(x.amax(2), y.amax(1))
    position = torch.arange(h, device=x.device, dtype=x.dtype) / h
    soft = lambda v, keep: (torch.softmax(torch.where(keep, PEAK_SHARPNESS * v, -1e4), -2) * position[:, None]).sum(-2)
    week = fair_crps_draws(soft(x, mask[None]), soft(y, mask))
    present = count > 0
    return torch.where(present, energy, 0), torch.where(present, peak + week, 0)


def path_peak_loss(samples, truth, mask, weights, channels, problem, scenario, horizons):
    """Path loss on counts (log scale) or the first proportion target (native scale).
    Peak losses remain count-only. Locations and episodes keep the weekly objective's weights."""
    if not (scenario.path_loss_weight or scenario.peak_loss_weight or scenario.peak_log_loss_weight):
        return 0.
    k = next((i for i, c in enumerate(channels) if problem.target_units[c] == 'count'), 0)
    is_count = problem.target_units[channels[k]] == 'count'
    if not is_count and (scenario.peak_loss_weight or scenario.peak_log_loss_weight):
        raise ValueError('Proportion targets support native-scale path energy, not count peak losses')
    future = torch.as_tensor(np.asarray(horizons) > 0, device=samples.device)
    energy, peak = path_scores(samples[:, :, future, channels[k]], truth[:, future, channels[k]],
                              mask[:, future, channels[k]], log_counts=is_count)
    if scenario.first_peak_share:
        # Extending the forecast changes which maximum is learned. Keep the
        # full-path loss wherever the first four weeks have no observed labels.
        near = future & torch.as_tensor(np.asarray(horizons) <= 4, device=samples.device)
        observed = mask[:, near, channels[k]]
        _, early = path_scores(samples[:, :, near, channels[k]], truth[:, near, channels[k]], observed)
        peak = torch.where(observed.bool().any(1), torch.lerp(peak, early, scenario.first_peak_share), peak)
    w = weights[:, future, k].sum(1)
    loss = scenario.path_loss_weight * energy + scenario.peak_loss_weight * peak
    if scenario.peak_log_loss_weight:
        loss = loss + scenario.peak_log_loss_weight * peak_log_scores(
            samples[:, :, future, channels[k]], truth[:, future, channels[k]], mask[:, future, channels[k]])
    return (w * loss).sum()


def peak_log_scores(samples, truth, mask):
    """Differentiable log score of the true future peak week, per episode/location.

    Average each draw's soft peak probabilities, not its week position. The latter
    cannot distinguish a diffuse timing forecast from a concentrated one with the same mean.
    Only observed horizons participate; tied or entirely missing truth peaks do not score.
    """
    mask = mask.bool()
    logits = torch.where(mask[None], PEAK_SHARPNESS * torch.log1p(samples.clamp_min(0)), -1e4)
    log_probability = torch.logsumexp(torch.log_softmax(logits, dim=2), dim=0) - np.log(samples.shape[0])
    observed = torch.where(mask, truth, -torch.inf)
    maximum, week = observed.max(dim=1)
    unique = ((observed == maximum[:, None]) & mask).sum(1) == 1
    score = -log_probability.gather(1, week[:, None]).squeeze(1)
    return torch.where(unique, score, 0)


def sum_wis_weights(episodes, horizons):
    """One complete four-week admission total per issuance; equal seasons/geographies."""
    from chromantis.dataset.cv import season
    future = np.flatnonzero(np.asarray(horizons) > 0)
    if len(future) != 4:
        raise ValueError('Sum WIS needs exactly four future weeks')
    totals = []
    for e in episodes:
        y = e['Y'][future]
        valid = y[:, :, 1].all(0)
        dates = [e['target_dates'][i] for i in future]
        if len({season(d) for d in dates}) != 1:
            valid[:] = False
        total = np.stack((y[:, :, 0].sum(0), valid), axis=1)[None]
        totals.append(dict(e, Y=total, target_dates=(dates[-1],)))
    return loss_cell_weights(totals, [1, *([0] * (y.shape[1] - 1))])[:, :, :1]


def four_week_sum_wis(samples, truth, mask, horizons):
    """Sum intact sample trajectories, then take quantiles (never sum quantiles)."""
    from chromantis.model.series import quantile_loss
    future = np.flatnonzero(np.asarray(horizons) > 0).tolist()
    draws = samples[:, :, future, :1].sum(2, keepdim=True)
    y = truth[:, future, :1].sum(1, keepdim=True)
    valid = mask[:, future, :1].all(1, keepdim=True)
    q = torch.quantile(draws, draws.new_tensor(LEVELS), dim=0)
    return quantile_loss(q, y, valid)


def release_mask(scenario, units, shape, release_rng, delay_rng, device):
    """Number of trailing reports to hide per episode and signal, shared by all states."""
    n, weeks = shape
    channels = np.array([scenario.release_unit in ('all', unit) for unit in units])
    if not channels.any():
        raise ValueError('No input histories match the release unit')
    spans = (release_rng.random(n) < scenario.release_dropout).astype(int)
    if scenario.long_outages:
        lengths = release_rng.integers(1, 13, size=n)
        spans *= np.where(lengths > 6, weeks, lengths)
    elif scenario.uniform_outages:
        # With 12 weeks of input the paired draws of 1–6 are unchanged.
        spans *= release_rng.integers(1, weeks+1, size=n)
    gaps = spans[:, None] * channels
    if scenario.ed_delay:
        ed = np.asarray(units) == 'proportion'
        if not ed.any():
            raise ValueError('ED delay requires a proportion input')
        gaps[:, ed] += (delay_rng.random(n) < scenario.ed_delay)[:, None]
    age = torch.arange(weeks, 0, -1, device=device)
    return (age[:, None] <= torch.as_tensor(gaps, device=device)[:, None, :])[..., None]


def wave_factors(mode, values, generator):
    """One multiplier per training episode and signal, shared across states and weeks."""
    factors = torch.randint(3,(len(values),1,2,1),device=values.device,generator=generator)
    if mode.startswith('symmetric_'):
        mode = mode.removeprefix('symmetric_')
        factors -= 1
        # Match each episode's multiplier in the two single-channel arms.
        factors[:,:,1] = factors[:,:,0]
    if mode=='admissions':
        factors[:,:,1] = 0
    elif mode=='ed':
        factors[:,:,0] = 0
    elif mode=='joint':
        factors[:,:,1] = factors[:,:,0]
    elif mode!='independent':
        raise ValueError(mode)
    return torch.exp2(-factors.to(values.dtype))


def fit_component(train, validation, channels, component, options, problem, scenario, seed, device, epochs=None, augmenter=None):
    seed = seed + 10000 * component
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    augmentation_rng = np.random.default_rng(seed + 700000)
    if scenario.rise_weight and (list(channels)!=[0,1] or tuple(train[0]['input_names'])!=tuple(problem.targets)
                                 or train[0]['locations'][-1]!='US'):
        raise ValueError('Rise scoring needs paired targets with US last')
    if scenario.wave_scale!='none':
        if (tuple(problem.target_units)!=('count','proportion') or tuple(train[0]['input_names'])!=tuple(problem.targets)
                or list(channels)!=[0,1]):
            raise ValueError('Wave scaling needs one paired admission and ED model')
        wave_rng = torch.Generator(device=device).manual_seed(seed + 750000)
    if scenario.release_dropout or scenario.ed_delay:
        # Use separate streams so that adding an ED delay never changes the common outages.
        release_rng = np.random.default_rng(seed + 730000)
        delay_rng = np.random.default_rng(seed + 740000)
    selecting = validation is not None
    budget = scenario.epochs if epochs is None else epochs
    if augmenter is not None and augmenter.transport_missingness and 'covariate_trained' in options:
        options = dict(options)
        possible = (~augmenter.cov_support | augmenter.cov_visible).any(axis=(0, 1))
        options['covariate_trained'] = (np.asarray(options['covariate_trained']) & possible).tolist()
    factory = Model
    if scenario.encoder in ('series_mlp', 'series_mixer'):
        from chromantis.model.series import SeriesModel
        factory = SeriesModel
        options = dict(options, growth_anchor=scenario.growth_anchor)
    horizons = problem.model_horizons(scenario)
    if scenario.pathogen_inputs and scenario.fit_partition != 'all':
        # IndependentBundle selects only this component's channels. Avoid evaluating unused masks.
        options = dict(options, input_pathogen=problem.target_groups[channels[0]])
    paths = []
    if scenario.continuations != 'none':
        from chromantis.model.continuations import build_library, exclusions
        # The retrieved four-week changes condition the encoder even for longer decoders.
        if tuple(problem.target_units)!=('count','proportion') or tuple(problem.horizons[:4])!=(1,2,3,4) or len(channels)!=2:
            raise ValueError('Continuation library needs one admissions and ED pair with forecast weeks 1–4')
        if scenario.continuations=='paths':
            paths = build_library(*unique_truth(train, with_dates=True),options['location_ids'],options['populations'])
        options = dict(options,continuations=scenario.continuations,path_sizes=[len(x) for x in paths])
        exclude = exclusions(train,device)
        if selecting:
            vexclude = exclusions(validation,device)
    model = factory(horizons=horizons, scale=loss_scales(unique_truth(train), problem.target_units), **options).to(device)
    for c,bank in enumerate(paths):
        getattr(model.continuations,f'paths{c}').copy_(bank)
    signal_rng = None
    if scenario.masked_signal_weight:
        signal_rng = torch.Generator(device=device).manual_seed(seed + 710000)
    ili = None
    if scenario.state_pretrain_steps:
        pretrain_panel(model, state_pretrain_panel(train, problem, scenario), problem, scenario,
                       channels, seed, device, scenario.state_pretrain_steps, 'state_ed_pretrain')
        torch.manual_seed(seed)
    elif scenario.ili_series.endswith('_pair'):
        from .source_pairs import pretrain
        pretrain(model, train, problem, scenario, seed, device)
        torch.manual_seed(seed)
    elif scenario.ili_training != 'none' and scenario.encoder == 'mlp':
        pretrain_panel(model, historical_panel(scenario.ili_path, train, problem, scenario), problem, scenario,
                       channels, seed, device, scenario.ili_steps, 'historical_panel_pretrain')
        torch.manual_seed(seed)  # Match modern minibatch ordering after transfer initialization.
    elif scenario.ed_pretrain_steps:
        pretrain_panel(model, ed_pseudo_panel(train, problem, scenario), problem, scenario, channels, seed, device,
                       scenario.ed_pretrain_steps, 'ed_pseudo_pretrain')
        torch.manual_seed(seed)  # Match modern minibatch ordering after transfer initialization.
    elif scenario.autoencoder_pretrain_steps:
        autoencoder_pretrain(model, pretraining_corpus(train, problem, scenario), problem, scenario, channels, seed, device)
        torch.manual_seed(seed)
    elif scenario.ili_training != 'none':
        from chromantis.model.series import HistoricalILI
        ili = HistoricalILI(scenario.ili_path, scenario.lookback, device, units=scenario.ili_units, steps=scenario.ili_steps)
        if scenario.ili_training == 'pretrain':
            ili.pretrain(model, seed)
            torch.manual_seed(seed)  # Match modern minibatch ordering after transfer initialization.
    values, available, y, y_mask, cal, cov = to_tensors(train, device)
    future_rng = None
    if scenario.future_signal_weight:
        histories = [e['future_signal_history'] for e in train]
        future_history = tuple(
            torch.as_tensor(np.stack([e[name] for e in histories]), device=device) if name in histories[0] else None
            for name in ('values', 'available', 'covariates'))
        future = problem.future_indices(scenario)
        covariate_labels = torch.as_tensor(np.stack([e['future_covariate_values'] for e in train]), device=device)
        covariate_observed = torch.as_tensor(np.stack([e['future_covariate_available'] for e in train]), device=device)
        covariate_observed &= model.covariate_trained[model.future_signal_covariate_indices]
        locations = list(train[0]['locations'])
        future_labels = model.future_signal_labels(y[:, future], covariate_labels, locations)
        future_observed = torch.cat((y_mask[:, future], covariate_observed), dim=2)
        if not future_observed.any((0, 1, 3)).all():
            raise ValueError('Each future signal must have observed labels in the fit partition')
        if scenario.future_signal_inputs == 'subset':
            future_rng = torch.Generator(device=device).manual_seed(seed + 720000)
    weights = objective_weights(train, problem, scenario, channels)
    if scenario.season_bag or scenario.far_share:
        weights = training_mix(weights, train, horizons, seed - 10000 * component, scenario.season_bag, scenario.far_share)
    weights = torch.as_tensor(weights, device=device)
    total_weights = torch.as_tensor(sum_wis_weights(train, horizons), device=device) if scenario.sum_wis_weight and 0 in channels else None
    if selecting:
        vvalues, vavailable, vy, vy_mask, vcal, vcov = to_tensors(validation, device)
        if scenario.training_target_lag:
            vvalues[:, -scenario.training_target_lag:] = 0
            vavailable[:, -scenario.training_target_lag:] = False
        vweights = torch.as_tensor(objective_weights(validation, problem, scenario, channels), device=device)
        if scenario.reconstruction_labels:
            # Select epochs on finalized future labels; reconstruction is auxiliary.
            vweights[:, np.asarray(horizons) <= 0] = 0
        if not float(vweights.sum()) > 0:
            raise ValueError(f'Component {component} (channels {channels}) has no weighted validation labels; '
                             'early stopping cannot select an epoch')
    optimizer = torch.optim.Adam(model.parameters(), lr=scenario.lr, weight_decay=scenario.weight_decay)
    best, best_state, best_epoch = float('inf'), None, 0
    history = []
    for epoch in range(budget):
        model.train()
        total = 0.
        masked_total = 0.
        future_total = 0.
        # Large members x batch products are split into gradient-accumulation chunks of at most
        # 1024 member-episodes (2026-10-06, GPU memory); the summed gradient equals the full
        # minibatch gradient. Default 128 members x 8 episodes is one chunk (unchanged).
        # 2026-10-24: chunks also scale with the future weeks (4096 member-episode-weeks), so
        # 36-week season models fit beside each other on one GPU; 4-week problems are unchanged.
        chunk = max(1, 4096 // (scenario.members * max(4, sum(h > 0 for h in horizons))))
        for batch_ids in torch.randperm(len(train), device=device).split(scenario.batch_size):
            optimizer.zero_grad()
            batch_loss = 0.
            chunks = batch_ids.split(chunk)
            first = chunks[0]
            for ids in chunks:
                scale = len(train) / len(batch_ids)
                batch_values, batch_available = values[ids], available[ids]
                batch_cov = None if cov is None else cov[ids]
                if augmenter is not None:
                    batch = augmenter.batch([train[i] for i in ids.tolist()], augmentation_rng)
                    batch_values, batch_available, _, _, _, batch_cov = to_tensors(batch, device)
                    if batch_cov is not None and cov is not None:
                        cov_visible = batch_cov[..., 1, :].bool() & cov[ids][..., 1, :].bool()
                        batch_cov[..., 0, :] *= cov_visible
                        batch_cov[..., 1, :] = cov_visible
                if scenario.covariate_dropout and batch_cov is not None:
                    # Whole-episode covariate outage (e.g. Kinsa feed missing), values and masks.
                    hidden = torch.as_tensor(rng.random(len(ids)) < scenario.covariate_dropout, device=device)
                    batch_cov = torch.where(hidden[:, None, None, None, None], torch.zeros_like(batch_cov), batch_cov)
                if scenario.training_target_lag:
                    # Simulate a reporting delay in the target history, not in future labels.
                    # Advanced indexing above creates copies; the stored episodes stay intact.
                    batch_values[:, -scenario.training_target_lag:] = 0
                    batch_available[:, -scenario.training_target_lag:] = False
                yb = y[ids]
                if scenario.wave_scale!='none':
                    factor = wave_factors(scenario.wave_scale,batch_values,wave_rng)
                    batch_values = batch_values * factor
                    if scenario.wave_scale.startswith('symmetric_'):
                        batch_values[:,:,1].clamp_max_(1.)
                if scenario.amplitude_sd:
                    # Amplitude augmentation (2026-11-21, flu search): one factor exp(N(0, sd)) per training episode
                    # multiplies its admission and ED-share inputs and labels, so the network sees epidemics bigger
                    # and smaller than the few training seasons; proportions are capped at 1. Training only.
                    factor = torch.as_tensor(np.exp(scenario.amplitude_sd * rng.standard_normal(len(ids))),
                                             dtype=batch_values.dtype, device=device)[:, None, None, None]
                    batch_values = batch_values * factor
                    yb = yb * factor
                    proportion_in = [c for c, unit in enumerate(train[0]['input_units']) if unit == 'proportion']
                    proportion_out = [c for c, unit in enumerate(problem.target_units) if unit == 'proportion']
                    batch_values[:, :, proportion_in] = batch_values[:, :, proportion_in].clamp_max(1)
                    yb[:, :, proportion_out] = yb[:, :, proportion_out].clamp_max(1)
                hide = (torch.rand(batch_values.shape, device=device) < scenario.autoencoder_mask
                        if scenario.autoencoder_mask else None)
                if scenario.newest_mask:
                    # Newest-week masking (2026-11-22, flu search): each location's newest week (all input histories)
                    # is hidden with this probability, as when a state's report is missing at the deadline.
                    newest = torch.zeros(batch_values.shape, dtype=torch.bool, device=device)
                    newest[:, -1] = (torch.rand(batch_values.shape[0], 1, batch_values.shape[-1], device=device)
                                     < scenario.newest_mask).expand(-1, batch_values.shape[2], -1)
                    hide = newest if hide is None else hide | newest
                if scenario.release_dropout or scenario.ed_delay:
                    missing = release_mask(scenario, train[0]['input_units'], batch_values.shape[:2],
                                           release_rng, delay_rng, device)
                    hide = missing.expand_as(batch_available) if hide is None else hide | missing
                if scenario.signal_dropout:
                    # Whole-signal dropout (2026-12-07): with this probability an episode loses one whole input signal
                    # (an input history or a covariate; every week and location), chosen uniformly, so the forecast
                    # must also be learned from the other signals. Labels are unchanged. Training only.
                    c = batch_values.shape[2]
                    k = 0 if batch_cov is None else batch_cov.shape[2]
                    drop = torch.as_tensor(rng.random(len(ids)) < scenario.signal_dropout, device=device)
                    which = torch.as_tensor(rng.integers(c + k, size=len(ids)), device=device)
                    gone = drop[:, None] & (which[:, None] == torch.arange(c + k, device=device))  # [B, C+K]
                    dropped = gone[:, None, :c, None].expand(batch_values.shape)
                    hide = dropped if hide is None else hide | dropped
                    if k:
                        batch_cov = torch.where(gone[:, None, c:, None, None], torch.zeros_like(batch_cov), batch_cov)
                samples = model(values=batch_values, available=batch_available, calendar=cal[ids], hide=hide,
                                covariates=batch_cov, locations=list(train[0]['locations']), members=scenario.members,
                                **({'exclude_years':exclude[ids]} if scenario.continuations!='none' else {}))
                if scenario.wave_scale!='none':
                    # Use the original revised labels for all losses. Small waves
                    # keep their weight, even in the native-unit objective.
                    samples = samples / factor[None]
                score = prediction_loss(model, samples[:, :, :, channels], yb[:, :, channels], y_mask[ids][:, :, channels])
                loss = (weights[ids] * score / model.scale[channels]).sum() * scale
                if scenario.autoencoder_weight:
                    loss = loss + scenario.autoencoder_weight * reconstruction_loss(model)
                if signal_rng is not None:
                    masked = sample_hidden_signals(batch_available, batch_cov, model.covariate_trained, signal_rng)
                    rebuilt, history_values, observed = model.masked_signal_prediction(
                        batch_values, batch_available, cal[ids], list(train[0]['locations']), batch_cov, masked)
                    signal_loss = masked_signal_loss(rebuilt, history_values, observed)
                    loss = loss + scenario.masked_signal_weight * signal_loss * len(ids) / len(batch_ids)
                    masked_total += float(signal_loss.detach()) * len(ids) / len(train)
                if scenario.future_signal_weight:
                    fv, fa, fc = (tensor[ids] if tensor is not None else None for tensor in future_history)
                    if future_rng is not None:
                        hidden = sample_future_signal_subset(len(ids), fa.shape[2], 0 if fc is None else fc.shape[2],
                                                             future_rng, device)
                        fv, fa, fc = mask_future_signal_inputs(fv, fa, fc, hidden)
                    present = fa.any((1, 2, 3))
                    if fc is not None:
                        present |= (fc[..., 1, :].bool() & model.covariate_trained).any((1, 2, 3))
                    predictions = model.future_signal_predictions(fv, fa, cal[ids], locations, fc)
                    signal_loss = masked_signal_loss(predictions, future_labels[ids],
                                                     future_observed[ids] & present[:, None, None, None])
                    loss = loss + scenario.future_signal_weight * signal_loss * len(ids) / len(batch_ids)
                    future_total += float(signal_loss.detach()) * len(ids) / len(train)
                if scenario.latent_model == 'cvae':
                    # Posterior-latent draws should reproduce the observed future (fair CRPS, same
                    # cell weights); KL ties the posterior to the history-only prior used in forecasting.
                    posterior = model(values=batch_values, available=batch_available, calendar=cal[ids], hide=hide,
                                      covariates=batch_cov, locations=list(train[0]['locations']), members=scenario.members,
                                      future=(yb, y_mask[ids]))
                    post_score = prediction_loss(model, posterior[:, :, :, channels], yb[:, :, channels], y_mask[ids][:, :, channels])
                    loss = loss + scenario.cvae_weight * (weights[ids] * post_score / model.scale[channels]).sum() * scale
                    loss = loss + scenario.kl_weight * model.last_kl.mean()
                admissions = [i for i, c in enumerate(channels) if problem.target_units[c] == 'count']
                if scenario.log_loss_weight and admissions:
                    # Weekly admissions on the log(1 + count) scale, the Hub log score's scale.
                    # Log-unit CRPS/pinball is already relative, so it is not divided by a level scale.
                    chosen = [channels[i] for i in admissions]
                    log_score = prediction_loss(model, torch.log1p(samples[:, :, :, chosen].clamp_min(0)),
                                                torch.log1p(yb[:, :, chosen].clamp_min(0)), y_mask[ids][:, :, chosen])
                    loss = loss + scenario.log_loss_weight * (weights[ids][:, :, admissions] * log_score).sum() * scale
                if scenario.extra_log_weight and admissions:
                    # Only future admissions. Use the same masked history seen by this forward pass.
                    chosen = [channels[i] for i in admissions]
                    inputs = [train[0]['target_input_indices'][c] for c in chosen]
                    h = problem.future_indices(scenario)
                    visible = batch_available.bool() if hide is None else batch_available.bool() & ~hide
                    aux = excess_score(model, samples[:, :, h][:, :, :, chosen], yb[:, h][:, :, chosen],
                                       y_mask[ids][:, h][:, :, chosen], batch_values[:, :, inputs],
                                       visible[:, :, inputs], scenario.excess_weeks)
                    loss = loss + scenario.extra_log_weight * (weights[ids][:, h][:, :, admissions] * aux).sum() * scale
                loss = loss + path_peak_loss(samples, yb, y_mask[ids], weights[ids], channels, problem, scenario, horizons) * scale
                if scenario.change_weight:
                    h = problem.future_indices(scenario)[:4]
                    aux = change_loss(samples[:,:,h][:,:,:,channels], yb[:,h][:,:,channels],
                                      y_mask[ids][:,h][:,:,channels], weights[ids][:,h],
                                      [problem.target_units[c] for c in channels], scenario.curvature_share)
                    loss = loss + scenario.change_weight * aux * scale
                if scenario.long_change_weight:
                    h = problem.future_indices(scenario)
                    aux = change_loss(samples[:,:,h][:,:,:,channels], yb[:,h][:,:,channels],
                                      y_mask[ids][:,h][:,:,channels], weights[ids][:,h],
                                      [problem.target_units[c] for c in channels])
                    loss = loss + scenario.long_change_weight * aux * scale
                if scenario.movement_weight:
                    h = problem.future_indices(scenario)[:4]
                    aux = movement_loss(samples[:,:,h][:,:,:,channels], yb[:,h][:,:,channels],
                                        y_mask[ids][:,h][:,:,channels], weights[ids][:,h],
                                        [problem.target_units[c] for c in channels])
                    loss = loss + scenario.movement_weight * aux * scale
                if scenario.rise_weight:
                    h = problem.future_indices(scenario)[:4]
                    visible = batch_available.bool() if hide is None else batch_available.bool() & ~hide
                    aux = rise_loss(samples[:,:,h],yb[:,h],y_mask[ids][:,h],weights[ids][:,h],
                                    batch_values,visible,scenario.collective_share)
                    loss = loss + scenario.rise_weight * aux * scale
                if scenario.turn_weight:
                    # Keep early stopping on the same weekly and peak objectives as the parent.
                    h = problem.future_indices(scenario)[:4]
                    aux = continuation_loss(samples[:, :, h, 0], yb[:, h, 0], y_mask[ids][:, h, 0], weights[ids][:, h, 0])
                    loss = loss + scenario.turn_weight * aux * scale
                if total_weights is not None:
                    sum_score = four_week_sum_wis(samples, yb, y_mask[ids], horizons)
                    loss = loss + scenario.sum_wis_weight * (total_weights[ids] * sum_score / (4 * model.scale[:1])).sum() * scale
                if ili is not None and scenario.ili_training == 'joint' and ids is first:
                    loss = loss + scenario.ili_weight * ili.loss(model)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                batch_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += batch_loss * len(batch_ids) / len(train)
        val = None
        if selecting:
            model.eval()
            val = 0.
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.device(device)] if str(device).startswith("cuda") else []):
                torch.manual_seed(seed + 900000)
                # Same episodes per pass as before for 4-week problems; 36-week models split further (2026-10-24).
                weeks = max(4, sum(h > 0 for h in horizons))
                for ids in torch.arange(len(validation), device=device).split(
                        min(scenario.batch_size, max(1, 8192 // (scenario.validation_members * weeks)))):
                    samples = model(values=vvalues[ids], available=vavailable[ids], calendar=vcal[ids],
                                    covariates=None if vcov is None else vcov[ids],
                                    locations=list(validation[0]['locations']), members=scenario.validation_members,
                                    **({'exclude_years':vexclude[ids]} if scenario.continuations!='none' else {}))
                    score = prediction_loss(model, samples[:, :, :, channels], vy[ids][:, :, channels], vy_mask[ids][:, :, channels])
                    val += float((vweights[ids] * score / model.scale[channels]).sum())
                    admissions = [i for i, c in enumerate(channels) if problem.target_units[c] == 'count']
                    if scenario.log_loss_weight and admissions:
                        chosen=[channels[i] for i in admissions]
                        log_score=prediction_loss(model,torch.log1p(samples[:,:,:,chosen].clamp_min(0)),
                            torch.log1p(vy[ids][:,:,chosen].clamp_min(0)),vy_mask[ids][:,:,chosen])
                        val += scenario.log_loss_weight * float((vweights[ids][:,:,admissions] * log_score).sum())
                    if not scenario.weekly_selection:
                        val += float(path_peak_loss(samples, vy[ids], vy_mask[ids], vweights[ids], channels, problem, scenario, horizons))
            if not np.isfinite(val):
                raise ValueError(f'Nonfinite validation loss at epoch {epoch + 1}, component {component}')
            if val < best:
                best, best_epoch, best_state = val, epoch + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch + 1, loss=total, validation_loss=val))
        if signal_rng is not None:
            history[-1]['masked_signal_loss'] = masked_total
        if scenario.future_signal_weight:
            history[-1]['future_signal_loss'] = future_total
        print(json.dumps(dict(component=component, phase='select' if selecting else 'refit', **history[-1])), flush=True)
        if selecting and scenario.patience and epoch + 1 - best_epoch >= scenario.patience:
            break
    if selecting and scenario.patience and best_state is not None:
        model.load_state_dict(best_state)
    record = dict(channels=channels, best_epoch=best_epoch,
                 selected_epoch=(best_epoch if scenario.patience else scenario.epochs) if selecting else budget,
                 phase='select' if selecting else 'refit', epochs=budget, history=history,
                 fitting_episodes=len(train), validation_episodes=len(validation) if selecting else 0)
    return model.cpu(), record


def reconstruction_loss(model):
    """Mean squared error of the rebuilt input histories over observed cells (normalized model space)."""
    rebuilt, values, valid = model.last_reconstruction
    return (torch.where(valid, rebuilt - values, 0) ** 2).sum() / valid.sum().clamp_min(1)


def sample_hidden_signals(available, covariates, covariate_trained, generator):
    """Uniformly hide one observed signal if the episode contains another one."""
    present = available.bool().any((1, 3))
    if covariates is not None:
        cov_present = (covariates[..., 1, :].bool() & covariate_trained).any((1, 3))
        present = torch.cat((present, cov_present), dim=1)
    draw = torch.rand(present.shape, device=present.device, generator=generator).masked_fill(~present, -1.)
    chosen = draw.argmax(1, keepdim=True)
    return (chosen == torch.arange(present.shape[1], device=present.device)) & (present.sum(1, keepdim=True) > 1)


def sample_future_signal_subset(size, targets, covariates, generator, device):
    """Evenly choose an admissions, ED, all-covariate or random-subset omission."""
    channels = targets + covariates
    mode = torch.randint(4, (size, 1), device=device, generator=generator)
    signal = torch.arange(channels, device=device)
    random = torch.randint(1, 2 ** channels - 1, (size, 1), device=device, generator=generator)
    hidden = ((mode == 0) & (signal == 0)) | ((mode == 1) & (signal == 1))
    hidden |= (mode == 2) & (signal >= targets)
    hidden |= (mode == 3) & ((random & (1 << signal)) != 0)
    return hidden


def mask_future_signal_inputs(values, available, covariates, hidden):
    """Blank values and availability before any transformations or derived features."""
    channels = available.shape[2]
    available = available & ~hidden[:, None, :channels, None]
    if covariates is not None:
        covariates = torch.where(hidden[:, None, channels:, None, None], 0, covariates)
    return torch.where(available, values, 0), available, covariates


def masked_signal_loss(rebuilt, truth, observed):
    """Huber loss over hidden observed cells, with equal weight per supported signal."""
    errors = torch.where(observed, rebuilt - truth, 0)
    cell_losses = torch.nn.functional.smooth_l1_loss(errors, torch.zeros_like(errors), reduction='none')
    cells = observed.sum(dim=(0, 1, 3))
    return (cell_losses.sum(dim=(0, 1, 3)) / cells.clamp_min(1)).sum() / (cells > 0).sum().clamp_min(1)


def other_pathogen_panel(train, problem, scenario):
    """Other pathogens' histories of the panel as pseudo target series (autoencoder corpus, 2026-10-24).

    For each pathogen other than the targets' (COVID and RSV for flu), each target channel (e.g. flu admissions, flu ED share) is
    replaced by the same-unit series of that pathogen, multiplied per location by
    (fit-only Q95 of the target) / (Q95 of the other series on the same fitting weeks); ED
    pseudo-values are clipped to [0, 1]. Only weeks in the fit episodes' truth are kept,
    so held-out and early-stopping weeks never enter. Other inputs and covariates are
    unavailable. This transfers epidemic shapes; it is not observed flu."""
    from chromantis.dataset.episodes import episodes
    dates, truth = unique_truth(train, with_dates=True)
    with np.load(problem.panel) as p:
        panel = {k: p[k] for k in ('dates', 'locations', 'target_names', 'covariate_names', 'covariate_national_names')}
        source = p['targets'].copy()
        n_cov, n_nat = p['covariates'].shape[-1], p['covariates_national'].shape[-1]
    names = list(map(str, panel['target_names']))
    panel_dates = panel['dates'].astype(str)
    rows = np.isin(panel_dates, dates)
    result = []
    own = set(problem.target_groups)
    for group in sorted({sig.group for sig in problem.dataset.signals} - own):
        targets = np.full_like(source, np.nan)
        for c, signal in enumerate(problem.target_signals):
            other = next((s.name for s in problem.dataset.signals if s.group == group and s.unit == signal.unit), None)
            if other is None or other not in names:
                continue
            series = np.where(rows[:, None], source[:, :, names.index(other)], np.nan)
            for li in range(source.shape[1]):
                observed = truth[:, c, 0, li][truth[:, c, 1, li].astype(bool)]
                values = series[:, li][np.isfinite(series[:, li])]
                if observed.size < 10 or values.size < 10 or not np.quantile(values, .95) > 0:
                    continue
                pseudo = series[:, li] * np.quantile(observed, .95) / np.quantile(values, .95)
                targets[:, li, names.index(signal.name)] = np.clip(pseudo, 0, 1) if signal.unit == 'proportion' else pseudo
        pseudo_panel = dict(panel, targets=targets,
                            covariates=np.full((len(panel_dates), source.shape[1], n_cov), np.nan, np.float32),
                            covariates_national=np.full((len(panel_dates), n_nat), np.nan, np.float32))
        result.extend(future_only(episodes(pseudo_panel, problem, problem.input_names(scenario.input_set), scenario.lookback,
                                           'scheduled_final', problem.covariate_names(scenario.covariate_set),
                                           horizons=problem.model_horizons(scenario)), problem, scenario, require_labels=False))
    return result


def future_only(eps, problem, scenario, require_labels=True):
    """Keep future-week labels only; drop episodes with no input (or, if required, no label)."""
    future = np.asarray(problem.model_horizons(scenario)) > 0
    result = []
    for e in eps:
        e['target_available'] = e['target_available'] & future[:, None, None]
        e['target_values'] = np.where(e['target_available'], e['target_values'], 0).astype(np.float32)
        e['Y'] = np.stack((e['target_values'], e['target_available']), axis=2)
        if e['available'].any() and (e['target_available'].any() or not require_labels):
            result.append(e)
    return result


def pretraining_corpus(train, problem, scenario):
    corpus = []
    if scenario.autoencoder_corpus in ('ili', 'ili_pathogens'):
        corpus += historical_panel(scenario.ili_path, train, problem, scenario)
    if scenario.autoencoder_corpus in ('pathogens', 'ili_pathogens'):
        corpus += other_pathogen_panel(train, problem, scenario)
    if not corpus:
        raise ValueError('Empty autoencoder pretraining corpus')
    return corpus


def autoencoder_pretrain(model, corpus, problem, scenario, channels, seed, device):
    """`autoencoder_pretrain_steps` Adam updates on the extra-series corpus (2026-10-24).

    `reconstruct`: masked input reconstruction only (cells hidden with probability
    `autoencoder_mask`, 0.3 when unset); `forecast`: the modern forecast loss on the corpus's
    future weeks (as ILI pretraining); `both`: their sum. Batches of `batch_size` episodes."""
    task = scenario.autoencoder_pretrain_task
    forecasting = task in ('forecast', 'both')
    labelled = [e for e in corpus if e['target_available'].any()]
    if forecasting and not labelled:
        raise ValueError('No labelled pretraining episodes')
    pool = labelled if task == 'forecast' else corpus
    weights = torch.as_tensor(loss_cell_weights(labelled, problem.target_weights(scenario.loss_weights))[:, :, channels],
                              device=device) if forecasting else None
    row = {id(e): i for i, e in enumerate(labelled)}
    masking = scenario.autoencoder_mask or .3
    optimizer = torch.optim.Adam(model.parameters(), lr=scenario.lr, weight_decay=scenario.weight_decay)
    rng = np.random.default_rng(seed + 47000)
    members = scenario.members if forecasting else 2
    model.train()
    for step in range(scenario.autoencoder_pretrain_steps):
        chosen = rng.choice(len(pool), min(scenario.batch_size, len(pool)), replace=False)
        optimizer.zero_grad()
        parts = max(1, len(chosen) * members * max(4, sum(h > 0 for h in problem.model_horizons(scenario))) // 4096)
        for part in np.array_split(chosen, min(parts, len(chosen))):
            batch = [pool[i] for i in part]
            values, available, y, y_mask, cal, cov = to_tensors(batch, device)
            hide = torch.rand(values.shape, device=device) < masking if task != 'forecast' else None
            samples = model(values=values, available=available, calendar=cal, covariates=cov, hide=hide,
                            locations=list(batch[0]['locations']), members=members)
            loss = 0.
            if task != 'forecast':
                loss = loss + reconstruction_loss(model) * len(part) / len(chosen)
            if forecasting:
                ok = torch.as_tensor([id(e) in row for e in batch], device=device)
                w = weights[[row.get(id(e), 0) for e in batch]] * ok[:, None, None, None]
                score = prediction_loss(model, samples[:, :, :, channels], y[:, :, channels], y_mask[:, :, channels])
                loss = loss + (w * score / model.scale[channels]).sum() * len(labelled) / len(chosen)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite autoencoder pretraining loss')
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    print(json.dumps(dict(phase=f'autoencoder_pretrain_{task}', steps=scenario.autoencoder_pretrain_steps,
                          episodes=len(corpus), labelled=len(labelled), last_loss=float(loss.detach()))), flush=True)


def state_pretrain_panel(train, problem, scenario):
    """Pretrain on own-state ED percentages, then fine-tune on local observations.

    Only dates visible in the fitting partition enter pretraining, including when
    an inner validation block is masked. The held-out season never supplies labels.
    """
    from chromantis.dataset.build import load
    from chromantis.dataset.cv import masked
    from chromantis.dataset.episodes import episodes
    allowed = set()
    for e in train:
        allowed.update(d for d, ok in zip(e['context_dates'], e['available'].any(axis=(1, 2))) if ok)
        allowed.update(d for d, ok in zip(e['target_dates'], e['target_available'].any(axis=(1, 2))) if ok)
    panel = load(problem.panel)
    k = list(panel['covariate_names']).index('state_flu_proportion')
    panel['targets'] = panel['covariates'][..., k:k+1].copy()
    panel = masked(panel, np.isin(panel['dates'].astype(str), list(allowed)))
    return [e for e in episodes(panel, problem, problem.input_names(scenario.input_set),
                               scenario.lookback, 'scheduled_final',
                               problem.covariate_names(scenario.covariate_set))
            if e['context_dates'][-1] in allowed]


def historical_panel(path, train, problem, scenario):
    """Pre-August-2022 state ILI as pseudo flu admission/ED panel episodes (flu MLP pretraining).

    Each location's ILI is multiplied by (fit-only modern Q95 of that location's flu
    admissions, or flu ED proportion) / (historical Q95 of its ILI), so the pseudo series
    lives in the modern channel's units; ED pseudo-values are clipped to [0, 1]. Only the
    flu admission and flu ED channels exist; COVID/RSV, covariates and the US (no national
    ILI series in the archive) are unavailable. Only the four future horizons are labels.
    This transfers the shape of past epidemics; it is not observed historical admissions."""
    # Keep type-specific waves separate so no forecast can cross a source boundary.
    keys = ('plus', 'plus_a', 'plus_b') if scenario.ili_series == 'types' else (scenario.ili_series,)
    with np.load(path) as d:
        dates = d['dates'].astype(str)
        sources = [str(v).upper() for v in d['locations']]
        if max(dates) >= '2022-08-01':
            raise ValueError('Historical ILI must end before the modern panel')
        return [e for key in keys for e in historical_episodes(
            d[key].astype(float), dates, sources, train, problem, scenario)]


def historical_episodes(ili, dates, sources, train, problem, scenario):
    from chromantis.dataset.episodes import episodes
    locations = list(train[0]['locations'])
    truth = unique_truth(train)  # [dates, C, value/available, L], fit-only truth
    dataset_names = [signal.name for signal in problem.dataset.signals]
    targets = np.full((len(dates), len(locations), len(dataset_names)), np.nan, dtype=np.float32)
    for li, loc in enumerate(locations):
        if loc.upper() not in sources:
            continue
        series = ili[:, sources.index(loc.upper())]
        if not np.isfinite(series).sum() or not np.nanquantile(series, .95) > 0:
            continue
        for c, signal in enumerate(problem.target_signals):
            observed = truth[:, c, 0, li][truth[:, c, 1, li].astype(bool)]
            if observed.size:
                pseudo = series * np.quantile(observed, .95) / np.nanquantile(series, .95)
                panel_channel = dataset_names.index(signal.name)
                targets[:, li, panel_channel] = np.clip(pseudo, 0, 1) if signal.unit == 'proportion' else pseudo
    names = problem.covariate_names(scenario.covariate_set)
    with np.load(problem.panel) as p:
        state_names, national_names = p['covariate_names'], p['covariate_national_names']
    panel = dict(dates=dates, locations=np.array(locations), target_names=np.array(dataset_names), targets=targets,
                 covariates=np.full((len(dates), len(locations), len(state_names)), np.nan, dtype=np.float32),
                 covariates_national=np.full((len(dates), len(national_names)), np.nan, dtype=np.float32),
                 covariate_names=state_names, covariate_national_names=national_names)
    result = []
    horizons = problem.model_horizons(scenario)
    future = np.asarray(horizons) > 0
    for e in episodes(panel, problem, problem.input_names(scenario.input_set), scenario.lookback,
                      'scheduled_final', names, horizons=horizons):
        e['target_available'] = e['target_available'] & future[:, None, None]
        e['target_values'] = np.where(e['target_available'], e['target_values'], 0).astype(np.float32)
        e['Y'] = np.stack((e['target_values'], e['target_available']), axis=2)
        if e['target_available'].any():
            result.append(e)
    return result


def ed_pseudo_panel(train, problem, scenario):
    """Pseudo admission episodes from the fit-only truth (RSV, user request 2026-10-13: "think outside the box").

    Where a location's admission target is unobserved but its ED share is (RSV admissions before
    mandatory reporting, 2022-10 to 2024-10), the admission label is ED x (Q95 of the location's
    observed admissions / Q95 of its ED share on the same weeks). Observed values stay as they are;
    other input histories (flu, COVID) come from the panel truth on the same weeks. Only dates in
    the fit episodes' truth are used, so held-out and early-stopping weeks never enter. This
    transfers the shape of earlier RSV seasons through ED; it is not observed admissions."""
    from chromantis.dataset.episodes import episodes
    dates, truth = unique_truth(train, with_dates=True)
    units = problem.target_units
    count, share = units.index('count'), units.index('proportion')
    adm, adm_seen = truth[:, count, 0], truth[:, count, 1].astype(bool)
    ed, ed_seen = truth[:, share, 0], truth[:, share, 1].astype(bool)
    both = adm_seen & ed_seen
    pseudo = np.full(adm.shape, np.nan, np.float32)
    for li in range(adm.shape[1]):
        if both[:, li].sum() < 10 or not np.quantile(ed[both[:, li], li], .95) > 0:
            continue
        ratio = np.quantile(adm[both[:, li], li], .95) / np.quantile(ed[both[:, li], li], .95)
        pseudo[:, li] = np.where(adm_seen[:, li], adm[:, li], np.where(ed_seen[:, li], ed[:, li] * ratio, np.nan))
    with np.load(problem.panel) as p:
        panel_dates = p['dates'].astype(str)
        panel = dict(locations=p['locations'], target_names=p['target_names'], covariate_names=p['covariate_names'],
                     covariate_national_names=p['covariate_national_names'])
        full = p['targets'].copy()
        n_cov, n_nat = p['covariates'].shape[-1], p['covariates_national'].shape[-1]
    keep = np.isin(panel_dates, dates)
    names = list(map(str, panel['target_names']))
    full[~keep] = np.nan
    position = {d: i for i, d in enumerate(panel_dates)}
    rows = [position[d] for d in dates]
    full[rows, :, names.index(problem.targets[count])] = pseudo
    full[rows, :, names.index(problem.targets[share])] = np.where(ed_seen, ed, np.nan)
    panel.update(dates=panel_dates, targets=full,
                 covariates=np.full((len(panel_dates), full.shape[1], n_cov), np.nan, np.float32),
                 covariates_national=np.full((len(panel_dates), n_nat), np.nan, np.float32))
    horizons = problem.model_horizons(scenario)
    future = np.asarray(horizons) > 0
    result = []
    for e in episodes(panel, problem, problem.input_names(scenario.input_set), scenario.lookback, 'scheduled_final',
                      problem.covariate_names(scenario.covariate_set), horizons=horizons):
        e['target_available'] = e['target_available'] & future[:, None, None]
        e['target_values'] = np.where(e['target_available'], e['target_values'], 0).astype(np.float32)
        e['Y'] = np.stack((e['target_values'], e['target_available']), axis=2)
        if e['target_available'].any():
            result.append(e)
    return result


def pretrain_panel(model, hist, problem, scenario, channels, seed, device, steps, phase):
    """`steps` Adam updates of the modern loss, each on `batch_size` pseudo-panel episodes `hist`.

    Batch size matches modern training (a 64-episode batch exceeded GPU memory at 256 members, 2026-10-06)."""
    weights = torch.as_tensor(loss_cell_weights(hist, problem.target_weights(scenario.loss_weights))[:, :, channels], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=scenario.lr, weight_decay=scenario.weight_decay)
    rng = np.random.default_rng(seed + 31000)
    model.train()
    for step in range(steps):
        batch_ids = torch.as_tensor(rng.choice(len(hist), min(scenario.batch_size, len(hist)), replace=False), device=device)
        optimizer.zero_grad()
        for ids in batch_ids.split(max(1, 1024 // scenario.members)):  # same accumulation as modern training
            values, available, y, y_mask, cal, cov = to_tensors([hist[i] for i in ids.tolist()], device)
            samples = model(values=values, available=available, calendar=cal, covariates=cov,
                            locations=list(hist[0]['locations']), members=scenario.members)
            score = prediction_loss(model, samples[:, :, :, channels], y[:, :, channels], y_mask[:, :, channels])
            loss = (weights[ids] * score / model.scale[channels]).sum() * len(hist) / len(batch_ids)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite historical pretraining loss')
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    print(json.dumps(dict(phase=phase, steps=steps, episodes=len(hist),
                          last_loss=float(loss.detach()))), flush=True)


def unique_truth(episodes_, with_dates=False):
    """[dates, C, value/available, L]: the truth of every calendar date, pooled across episodes.

    Only truth enters (loss scales, 2026-09-22): target cells, and context cells flagged
    known-final. The as-of context values of vintaged episodes (not known-final) are
    skipped; before this fix the first value seen per date was used, which in vintaged
    mode was usually the earliest as-of value. Finalized episodes hold truth only, so
    their scales are unchanged."""
    by_date = {}

    def add(values, available, day):
        stored, seen = by_date.setdefault(day, (np.zeros_like(values), np.zeros(values.shape, bool)))
        new = available & ~seen
        stored[new], seen[new] = values[new], True

    for e in episodes_:
        for values, available, day in zip(e['target_values'], e['target_available'], e['target_dates']):
            add(values, available, day)
        indices = e['target_input_indices']
        for values, available, final, day in zip(e['values'], e['available'], e['known_final'], e['context_dates']):
            add(values[list(indices)], (available & final)[list(indices)], day)
    targets = len(episodes_[0]['target_names'])
    dates = sorted(by_date)
    panel = np.zeros((len(by_date), targets, 2, len(episodes_[0]['locations'])), np.float32)
    for i, day in enumerate(dates):
        panel[i, :, 0], panel[i, :, 1] = by_date[day]
    return ([str(d) for d in dates], panel) if with_dates else panel


def fit_models(train, validation, full_train, problem, scenario, seed, device, pop, augmenter=None, selection_augmenter=None,
               keep_selection=False):
    """Select epochs if requested, then fit independent channel groups on full_train.

    `keep_selection=True` also returns the early-stopped inner-fit model, which never
    saw the validation weeks' labels (used to calibrate on those weeks)."""
    weights = problem.target_weights(scenario.loss_weights)
    if scenario.fit_partition == 'all':
        base_groups = [list(range(len(problem.targets)))]
    elif scenario.fit_partition == 'target':
        base_groups = [[i] for i in range(len(problem.targets))]
    else:
        labels = list(dict.fromkeys(problem.target_groups))
        base_groups = [[i for i, group in enumerate(problem.target_groups) if group == label] for label in labels]
    groups = [[c for c in group if weights[c] > 0] for group in base_groups]
    groups = [g for g in groups if g]
    models, records, selectors = [], [], []
    for i, channels in enumerate(groups):
        selected = scenario.epochs
        if validation is not None:
            selector, record = fit_component(train, validation, channels, i,
                                             model_options(train, problem, scenario, pop), problem, scenario, seed, device, augmenter=selection_augmenter)
            selectors.append(selector)
            records.append(record)
            selected = record['selected_epoch']
        if selected < 1:
            raise ValueError(f'Selected {selected} epochs for component {i}; refusing to refit with no training')
        model, record = fit_component(full_train, None, channels, i, model_options(full_train, problem, scenario, pop),
                                      problem, scenario, seed, device, epochs=selected, augmenter=augmenter)
        models.append(model)
        records.append(record)
    bundle = lambda parts: parts[0] if scenario.fit_partition == 'all' else IndependentBundle(parts, groups)
    model = bundle(models)
    if keep_selection:
        return model, records, bundle(selectors) if selectors else None
    return model, records


def evaluate(model, eps, eval_members, device, output, keep_samples=False):
    """Held-out quantiles from `eval_members` draws (in chunks of EVAL_CHUNK) per episode.

    `keep_samples` also saves the draws [episodes, members, horizons, channels, locations]
    (sampling models only; each draw is one trajectory over horizons, locations and channels).

    Count-target quantiles are rounded to integers; proportion targets are not."""
    model.eval()
    quantiles, truths, masks = [], [], []
    sum_quantiles, kept = [], []
    for e in eps:
        values = torch.as_tensor(e['values'][None], device=device)
        available = torch.as_tensor(e['available'][None], device=device)
        cal = torch.as_tensor(calendar([e['context_dates'][-1]]), device=device)
        cov = torch.as_tensor(e['covariates'][None], device=device) if 'covariates' in e else None
        initial_rng=torch.get_rng_state()
        initial_cuda=torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None
        with torch.no_grad():
            if model.config.get('direct_quantiles') and 'history_samples' in e:
                # One quantile forecast per sampled history, then their equal-weight mixture.
                bank = torch.as_tensor(e['history_samples'], device=device)
                m = len(bank)
                repeat = lambda x: None if x is None else x.expand(m, *x.shape[1:])
                each = model(values=bank, available=repeat(available), calendar=repeat(cal),
                             covariates=repeat(cov), locations=list(e['locations'])).cpu().numpy()
                direct = mixture_many(each)
                samples = None
            elif model.config.get('direct_quantiles'):
                direct = model(values=values, available=available, calendar=cal, covariates=cov, locations=list(e['locations']))[:, 0].cpu().numpy()
                samples = None
            elif 'history_samples' in e:
                # One conditional future per intact history (correction_noise > 0).
                bank=e['history_samples']
                if len(bank)!=eval_members:
                    raise ValueError('Evaluation history bank must match eval_members')
                chunks=[]
                for j in range(0,eval_members,EVAL_CHUNK):
                    history=torch.as_tensor(bank[j:j+EVAL_CHUNK],device=device)
                    m=len(history)
                    repeat=lambda x: None if x is None else x.expand(m,*x.shape[1:])
                    chunks.append(model(values=history,available=repeat(available),calendar=repeat(cal),
                        members=1,covariates=repeat(cov),locations=list(e['locations']))[0].cpu())
                samples=torch.cat(chunks).numpy()
            else:
                samples = torch.cat([model(values=values, available=available, calendar=cal,
                                       members=min(EVAL_CHUNK, eval_members - j),
                                       covariates=cov, locations=list(e['locations'])).cpu()
                                 for j in range(0, eval_members, EVAL_CHUNK)], dim=0).numpy()[:, 0]
        q = direct if model.config.get('direct_quantiles') else np.quantile(samples, LEVELS, axis=0)
        if 'mixture_episode' in e:
            other=e['mixture_episode']
            ov=torch.as_tensor(other['values'][None],device=device)
            oa=torch.as_tensor(other['available'][None],device=device)
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.device(device)] if initial_cuda is not None else []):
                torch.set_rng_state(initial_rng)
                if initial_cuda is not None:torch.cuda.set_rng_state(initial_cuda,device)
                if model.config.get('direct_quantiles'):
                    oq=model(values=ov,available=oa,calendar=cal,covariates=cov,locations=list(e['locations']))[:,0].cpu().numpy()
                    q=mixture_quantiles(q,oq)
                else:
                    draws=torch.cat([model(values=ov,available=oa,calendar=cal,members=min(EVAL_CHUNK,eval_members-j),
                        covariates=cov,locations=list(e['locations'])).cpu()
                        for j in range(0,eval_members,EVAL_CHUNK)]).numpy()[:,0]
                    samples=np.concatenate((samples[:eval_members//2],draws[eval_members//2:]))
                    q=np.quantile(samples,LEVELS,axis=0)
        if keep_samples and samples is not None:
            kept.append(samples.astype(np.float32))
        if samples is not None and len(e['target_dates']) == 4 and e['target_units'][0] == 'count':
            sum_quantiles.append(np.quantile(samples[:, :, 0].sum(axis=1), LEVELS, axis=0))
        count_channels = [i for i, unit in enumerate(e['target_units']) if unit == 'count']
        q[:, :, count_channels] = np.floor(q[:, :, count_channels] + .5)
        quantiles.append(q)
        truths.append(e['target_values'])
        masks.append(e['target_available'])
    q = np.stack(quantiles, axis=1)
    y, mask = np.stack(truths), np.stack(masks)
    # Standard reported inputs record which context cells received a finalized value
    # because nothing was archived by the deadline (reports star them).
    inputs = {name: np.stack([e[name] for e in eps]) for name in ('filled', 'available', 'covariates_filled')
              if name in eps[0]}
    if 'covariates' in eps[0] and 'covariates_filled' in inputs:
        inputs['covariates_available'] = np.stack([e['covariates'][..., 1, :] for e in eps]).astype(bool)
    if 'forecast_cutoff_utc' in eps[0]:
        inputs['forecast_cutoff_utc'] = np.array([e['forecast_cutoff_utc'] for e in eps])
    if kept:
        inputs['samples'] = np.stack(kept)
    if sum_quantiles:
        inputs['target_0_sum_quantiles'] = np.stack(sum_quantiles, axis=1)
    np.savez_compressed(output / 'forecasts.npz', quantiles=q, quantile_levels=LEVELS,
                        truth=y, mask=mask, context_end=[e['context_dates'][-1] for e in eps],
                        target_dates=[e['target_dates'] for e in eps], locations=eps[0]['locations'],
                        input_names=eps[0]['input_names'], input_units=eps[0]['input_units'],
                        target_names=eps[0]['target_names'], target_units=eps[0]['target_units'], **inputs)
    return [dict(context_end=e['context_dates'][-1]) for e in eps]


def input_scales(episodes, transform, ed_transform, populations, units, normalization='b0'):
    """Training-only scales (and logit centers) in each channel's model space."""
    import torch
    from chromantis.model.network import transform_counts, transform_proportions
    locations = episodes[0]['locations']
    # Count each context date once; do not overweight dates occurring in more windows.
    # The caller has already masked all observations outside the fitting partition.
    by_date = {}
    for episode in episodes:
        if episode['locations'] != locations:
            raise ValueError('Training episodes must share location order')
        for day, row in zip(episode['context_dates'], episode['X']):
            if day not in by_date:
                by_date[day] = row.copy()
            else:
                valid_row = row[:, 1].astype(bool)
                by_date[day][:, 0][valid_row] = row[:, 0][valid_row]
                by_date[day][:, 1][valid_row] = 1
    panel = torch.as_tensor(np.stack(list(by_date.values())))  # date, channel, (value, mask), location
    valid = panel[:, :, 1].bool()
    values = torch.where(valid, panel[:, :, 0], 0)
    population = torch.tensor([populations[loc] for loc in locations]) if populations else None
    transformed = torch.zeros_like(values)
    counts = [i for i, unit in enumerate(units) if unit == 'count']
    proportions = [i for i, unit in enumerate(units) if unit == 'proportion']
    if counts:
        transformed[:, counts] = transform_counts(values[:, counts], population, transform)
    if proportions:
        transformed[:, proportions] = transform_proportions(values[:, proportions], ed_transform)
    transformed = transformed.numpy()
    valid = valid.numpy()
    # One scale per channel AND location. Pooling locations set a single scale from
    # state-sized counts, so the US entered the model ~40x too large and its intervals
    # collapsed; each location is now normalized by its own history. Falls back to the
    # pooled value where a location has no observations of a channel.
    scales, offsets = [], []
    for c, unit in enumerate(units):
        if normalization not in ('b0', unit):
            scales.append([1.] * len(locations))
            offsets.append([0.] * len(locations))
            continue
        pooled = transformed[:, c][valid[:, c]]
        logit_channel = unit == 'proportion' and ed_transform == 'logit'
        floor = .1 if logit_channel else (1 if unit == 'count' and transform == 'raw' else .001)
        if logit_channel:
            fallback = max(float(pooled.std()) if pooled.size else 0, floor)
            pooled_offset = float(pooled.mean()) if pooled.size else 0.
        else:
            fallback = max(float(np.quantile(pooled, .95)) if pooled.size else 0, floor)
            pooled_offset = 0.
        channel_scales, channel_offsets = [], []
        for li in range(len(locations)):
            observed = transformed[:, c, li][valid[:, c, li]]
            if not observed.size:
                channel_scales.append(fallback)
                channel_offsets.append(pooled_offset)
            elif logit_channel:
                channel_offsets.append(float(observed.mean()))
                channel_scales.append(max(float(observed.std()), floor))
            else:
                channel_offsets.append(0.)
                channel_scales.append(max(float(np.quantile(observed, .95)), floor))
        scales.append(channel_scales)
        offsets.append(channel_offsets)
    result = dict(input_scale=scales)
    if ed_transform == 'logit':
        result['input_offset'] = offsets
    return result


def evaluate_hubs(model, panel, problem, scenario, held_out, seed, eval_members, device, output, prepare=None, first=None):
    """Standard forecast evaluation: each pathogen scored on inputs visible at its own Hub's deadline.

    Evaluates the held-out season once per Hub (`dataset.build.HUBS`, Wednesday reports
    from `cv.score_episodes`; `first` reuses already cut FluSight episodes), each with the
    same evaluation seed, so issuances with identical inputs get identical draws. Writes
    one `forecasts.npz` whose channel c comes from the evaluation of `CHANNEL_HUBS[c]`.
    `prepare` maps episodes before evaluation (e.g. a correction stage). `filled`/`available`
    hold channel c at its own Hub's deadline; `<name>_<hub>` keep every channel and
    covariate a Hub's forecasts saw, including every history in the recipe's input set."""
    from pathlib import Path
    import shutil
    from chromantis.dataset import cv
    output = Path(output)
    parts = {}
    hubs = tuple(dict.fromkeys(hub for hub in problem.target_hubs if hub))
    if not hubs or not problem.reporting_errors:
        # Finalized evaluation inputs follow the source schedule, not a Hub deadline: one pass.
        hubs = hubs[:1] or ('flusight',)
    if scenario.save_samples and len(hubs) != 1:
        raise ValueError('Retained joint samples require a single Hub deadline')
    for hub in hubs:
        eps = first if hub == hubs[0] and first is not None else cv.score_episodes(panel, problem, scenario, held_out, hub)
        eps = prepare(eps) if prepare else eps
        folder = output / f'hub-{hub}'
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed + 1000)
        evaluate(model, eps, eval_members, device, folder, keep_samples=scenario.save_samples)
        with np.load(folder / 'forecasts.npz', allow_pickle=False) as data:
            parts[hub] = {k: data[k] for k in data.files}
        shutil.rmtree(folder)
    merged = dict(parts[hubs[0]])
    for name in ('context_end', 'target_dates', 'locations', 'truth', 'mask'):
        if any(not np.array_equal(parts[h][name], merged[name]) for h in hubs):
            raise ValueError(f'Hub evaluations differ in {name}; Hub deadlines must only change inputs')
    for c, hub in enumerate(problem.target_hubs):
        hub = hub if hub in parts else hubs[0]
        merged['quantiles'][:, :, :, c] = parts[hub]['quantiles'][:, :, :, c]
    for hub in hubs:
        if 'forecast_cutoff_utc' in parts[hub]:
            merged[f'forecast_cutoff_utc_{hub}'] = parts[hub]['forecast_cutoff_utc']
        for name in ('filled', 'available', 'covariates_filled', 'covariates_available'):
            if name in parts[hub]:
                merged[f'{name}_{hub}'] = parts[hub][name]
    for name in ('forecast_cutoff_utc', 'covariates_filled', 'covariates_available'):
        merged.pop(name, None)
    np.savez_compressed(output / 'forecasts.npz', **merged)
    return [dict(context_end=d) for d in merged['context_end']]


def mixture_many(q):
    """Equal mixture over axis 1 of quantile functions q [levels, members, ...] (linear, constant tails)."""
    u = (np.arange(256) + .5) / 256
    w = np.stack([np.interp(u, LEVELS, np.eye(len(LEVELS))[k]) for k in range(len(LEVELS))], 1)
    draws = np.tensordot(w, q, axes=(1, 0))  # [u, members, ...]
    return np.quantile(draws.reshape(-1, *q.shape[2:]), LEVELS, axis=0)


def mixture_quantiles(a,b):
    """Equal CDF mixture, linearly interpolated quantile functions, constant tails."""
    shape=a.shape
    a=a.reshape(len(LEVELS),-1);b=b.reshape(len(LEVELS),-1)
    # Deterministic probability quadrature avoids noisy resampling of direct heads.
    u=(np.arange(2048)+.5)/2048
    out=np.empty_like(a)
    for i in range(a.shape[1]):
        draws=np.r_[np.interp(u,LEVELS,a[:,i]),np.interp(u,LEVELS,b[:,i])]
        out[:,i]=np.quantile(draws,LEVELS)
    return out.reshape(shape)

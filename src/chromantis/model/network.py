"""The probabilistic forecasting network, its transforms and checkpoint format."""
import math
import torch
from .geographic import GEOGRAPHIC, GeographicMessage, COORDINATES
from .covariates import CovariateEncoder, signed_log, trailing_mean, multiscale_features
from torch import nn
import torch.nn.functional as F

COUNT_TRANSFORMS = ('raw', 'rate', 'sqrt', 'fourth_root', 'log1p')
ED_TRANSFORMS = ('linear', 'logit', 'fourth_root')
ED_BOUNDS = (.0001, .9999)
LOCAL_LATENT = 4


def transform_counts(counts, population, transform):
    """Admissions into model space: raw counts, or a transform of the rate per 100,000."""
    if transform == 'raw':
        return counts
    rate = counts.clamp_min(0) * (100000 / population)
    if transform == 'rate':
        return rate
    if transform == 'sqrt':
        return rate.sqrt()
    if transform == 'fourth_root':
        return rate.pow(.25)
    if transform == 'log1p':
        return rate.log1p()
    raise ValueError(f'Unknown count transform: {transform}')


def invert_counts(values, population, transform):
    """Nonnegative model-space values back to admission counts."""
    if transform == 'raw':
        return values
    if transform == 'rate':
        rate = values
    elif transform == 'sqrt':
        rate = values.square()
    elif transform == 'fourth_root':
        rate = values.pow(4)
    elif transform == 'log1p':
        rate = values.expm1()
    else:
        raise ValueError(f'Unknown count transform: {transform}')
    return rate * (population / 100000)


def transform_proportions(proportions, transform):
    """ED proportions into model space; logit clamps to the decoder's bounds."""
    if transform == 'linear':
        return proportions
    if transform == 'logit':
        return torch.logit(proportions.clamp(*ED_BOUNDS))
    if transform == 'fourth_root':
        return proportions.clamp_min(0).pow(.25)
    raise ValueError(f'Unknown ED transform: {transform}')


def positive_residual(anchor, delta):
    """Softplus residual around a positive anchor [N,C,L]; zero delta returns the anchor."""
    positive = anchor.clamp_min(.001)
    base = positive + torch.log(-torch.expm1(-positive))  # inverse softplus
    return F.softplus(base[None, :, None] + delta)


def horizon_residual(anchor, delta):
    """`positive_residual` with a per-horizon anchor [N,H,C,L]; identical when horizons share it."""
    positive = anchor.clamp_min(.001)
    base = positive + torch.log(-torch.expm1(-positive))
    return F.softplus(base[None] + delta)


def affine(modulation, z, local=None, local_z=None, local_scale=None):
    """Per-member scale and shift broadcast as [M,N,H,L,C,width]."""
    gamma, beta = modulation(z)[:, :, None, None, None, :].chunk(2, -1)
    if local is not None:
        local_gamma, local_beta = (local(local_z) * local_scale)[:, :, None, :, None, :].chunk(2, -1)
        gamma, beta = gamma + local_gamma, beta + local_beta
    return gamma, beta


def modulation_layer(inputs, width):
    layer = nn.Linear(inputs, 2 * width)
    nn.init.normal_(layer.weight, std=.02)
    nn.init.zeros_(layer.bias)
    return layer


def softplus_inverse(value):
    return torch.log(torch.expm1(torch.tensor(float(value))))


class TemporalEncoder(nn.Module):
    """Two small convolutions shared over weeks; pool mean and latest features."""
    def __init__(self, inputs, width):
        super().__init__()
        self.filters = nn.Sequential(nn.Conv1d(inputs, width, 3, padding=1), nn.SiLU(),
                                      nn.Conv1d(width, width, 3, padding=1), nn.SiLU())
        self.project = nn.Linear(2 * width, width)

    def forward(self, x):
        h = self.filters(x)
        return self.project(torch.cat((h.mean(-1), h[..., -1]), -1))


class MultiscaleEncoder(nn.Module):
    """Two width-three convolutions at each dilation; recent and broad pooling."""
    def __init__(self, inputs, width):
        super().__init__()
        sizes = [width // 3, width // 3, width - 2 * (width // 3)]
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(inputs, size, 3, padding=d, dilation=d), nn.SiLU(),
                          nn.Conv1d(size, size, 3, padding=d, dilation=d), nn.SiLU())
            for size, d in zip(sizes, (1, 2, 4))])
        self.project = nn.Linear(2 * width, width)

    def forward(self, x):
        features = [branch(x) for branch in self.branches]
        return self.project(torch.cat([v for h in features for v in (h.mean(-1), h[..., -1])], -1))


class RecurrentEncoder(nn.Module):
    """GRU over weeks (oldest to newest); last hidden state and mean of hidden states (2026-10-10)."""
    def __init__(self, inputs, width):
        super().__init__()
        self.gru = nn.GRU(inputs, width, batch_first=True)
        self.project = nn.Linear(2 * width, width)

    def forward(self, x):
        h, _ = self.gru(x.transpose(1, 2))
        return self.project(torch.cat((h.mean(1), h[:, -1]), -1))


class AttentionEncoder(nn.Module):
    """Two pre-norm self-attention layers over weeks with learned week positions (2026-10-10)."""
    def __init__(self, inputs, width, weeks=64):
        super().__init__()
        self.embed = nn.Linear(inputs, width)
        self.position = nn.Parameter(torch.zeros(weeks, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.project = nn.Linear(2 * width, width)

    def forward(self, x):
        h = self.embed(x.transpose(1, 2))
        h = self.layers(h + self.position[-h.shape[1]:])
        return self.project(torch.cat((h.mean(1), h[:, -1]), -1))


def weekly_state_summary(values, valid, locations):
    """[batch, features, weeks] from visible states, with changes on matched observations only."""
    states = valid.new_tensor([loc != 'US' for loc in locations])
    observed = valid & states
    count = observed.sum(-1).clamp_min(1)
    clean = torch.where(observed, values, 0.)
    mean = clean.sum(-1) / count
    variance = torch.where(observed, (clean - mean[..., None]).square(), 0.).sum(-1) / count
    paired = observed & observed.roll(1, 1)
    paired[:, 0] = False
    change = torch.where(paired, clean - clean.roll(1, 1), 0.)
    pairs = paired.sum(-1).clamp_min(1)
    total = states.sum().clamp_min(1)
    return torch.cat([mean, variance.sqrt(), change.sum(-1) / pairs, (change > 0).sum(-1) / pairs,
                      observed.sum(-1) / total, paired.sum(-1) / total], -1).transpose(1, 2)


def pooled_context(context, observed, locations):
    """Equal-weight observed state/DC mean plus a separate native-US token."""
    states = context.new_tensor([loc != 'US' for loc in locations], dtype=torch.bool)
    keep = observed & states[None]
    pooled = (context * keep[..., None]).sum(1) / keep.sum(1).clamp_min(1)[:, None]
    national = torch.zeros_like(pooled)
    if 'US' in locations:
        us = locations.index('US')
        national = context[:, us] * observed[:, us, None]
    return torch.cat((pooled, national), -1)


class SpatialBlock(nn.Module):
    """One pre-norm attention block across the location tokens of each episode."""
    def __init__(self, width, heads=4):
        super().__init__()
        if width % heads:
            raise ValueError('Spatial attention width must be divisible by its four heads')
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, h, observed=None):  # [N, L, width]
        original = h
        query = self.norms[0](h)
        padding = None
        if observed is not None:
            any_observed = observed.any(-1)
            # Attention needs one unmasked key even in an entirely missing episode.
            # Its result is discarded for that episode below.
            padding = ~observed.clone()
            padding[~any_observed, 0] = False
        h = h + self.attention(query, query, query, key_padding_mask=padding, need_weights=False)[0]
        h = h + self.feedforward(self.norms[1](h))
        return h if observed is None else torch.where(any_observed[:, None, None], h, original)


def grouped_attention(block, context, observed, locations, groups):
    """Share attention parameters while forbidding messages across named groups."""
    labels = [groups[loc] for loc in locations]
    result = context.clone()
    for group in sorted(set(labels)):
        indices = [i for i, label in enumerate(labels) if label == group]
        result[:, indices] = block(context[:, indices], observed[:, indices])
    return result


class PooledMessage(nn.Module):
    """Native-US broadcast or recipient-gated state-mean plus native-US message."""
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.message = nn.Linear(width if kind == 'national_broadcast' else 2 * width, width, bias=False)
        if kind == 'gated_pool':
            self.gate = nn.Linear(3 * width, width)

    def forward(self, context, observed, locations):
        summary = pooled_context(context, observed, locations)
        if self.kind == 'national_broadcast':
            return context + self.message(summary.chunk(2, -1)[1])[:, None]
        message = self.message(summary)[:, None]
        gate = torch.sigmoid(self.gate(torch.cat((context, summary[:, None].expand(-1, context.shape[1], -1)), -1)))
        return context + gate * message


class ModulatedDecoder(nn.Module):
    """Two residual blocks, each modulated by the same episode-level latent."""
    def __init__(self, width, latent, local=0, blocks=2):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(blocks)])
        self.modulations = nn.ModuleList([nn.Linear(latent, 2 * width) for _ in range(blocks)])
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                                    nn.Linear(width, width)) for _ in range(blocks)])
        self.output = nn.Linear(width, 1)
        for layer in self.modulations:
            nn.init.normal_(layer.weight, std=.02)
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.output.weight, std=.01)
        nn.init.zeros_(self.output.bias)
        if local:
            self.local_modulations = nn.ModuleList([modulation_layer(local, width) for _ in range(blocks)])
            self.local_scale = nn.Parameter(softplus_inverse(1))

    def forward(self, h, z, local_z=None):
        hidden = h[None]
        local = getattr(self, 'local_modulations', [None] * len(self.blocks))
        scale = F.softplus(self.local_scale) if hasattr(self, 'local_scale') else None
        for norm, modulation, local_modulation, block in zip(self.norms, self.modulations, local, self.blocks):
            gamma, beta = affine(modulation, z, local_modulation, local_z, scale)
            hidden = hidden + block(norm(hidden) * (1 + gamma) + beta)
        return self.output(hidden)


class ForecastHead(nn.Module):
    """Identical per-group designs; each group learns its own readout and modulation."""
    def __init__(self, width, latent, local, kind, blocks=0):
        super().__init__()
        self.kind = 'residual2' if blocks and kind == 'legacy' else kind
        kind = self.kind
        if kind in ('quantile', 'quantile_small'):
            if blocks:
                self.residual_blocks = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
                    for _ in range(blocks)])
            self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3 if kind == 'quantile_small' else 23))
            nn.init.normal_(self.output[-1].weight, std=.01)
            nn.init.zeros_(self.output[-1].bias)
            if kind == 'quantile_small':
                # Two shared monotone shapes; only median and two spreads vary by forecast.
                self.shape_gaps = nn.Parameter(torch.zeros(2, 11))
        elif kind == 'residual2':
            self.output = ModulatedDecoder(width, latent, local, blocks or 2)
        elif kind == 'legacy':
            self.modulate = modulation_layer(latent, width)
            self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
            nn.init.normal_(self.output[-1].weight, std=.01)
            nn.init.zeros_(self.output[-1].bias)
            if local:
                self.local_modulate = modulation_layer(local, width)
                self.local_scale = nn.Parameter(softplus_inverse(1))
        else:
            raise ValueError(f'Unknown forecast head: {kind}')

    def forward(self, h, z, local_z):
        for block in getattr(self, 'residual_blocks', []):
            h = h + block(h)
        if self.kind == 'quantile_small':
            raw = self.output(h)
            shape = F.softplus(self.shape_gaps).cumsum(-1)
            shape = shape / shape[:, -1:]
            median = raw[..., :1]
            lower = median - F.softplus(raw[..., 1:2]) * shape[0].flip(-1)
            upper = median + F.softplus(raw[..., 2:3]) * shape[1]
            return torch.cat((lower, median, upper), -1).movedim(-1, 0).unsqueeze(-1)
        if self.kind == 'quantile':
            raw = self.output(h)
            median = raw[..., 11:12]
            lower = median - torch.flip(torch.cumsum(F.softplus(torch.flip(raw[..., :11], [-1])) * .05, -1), [-1])
            upper = median + torch.cumsum(F.softplus(raw[..., 12:]) * .05, -1)
            return torch.cat((lower, median, upper), -1).movedim(-1, 0).unsqueeze(-1)
        if self.kind == 'residual2':
            return self.output(h, z, local_z)
        local = getattr(self, 'local_modulate', None)
        scale = F.softplus(self.local_scale) if local is not None else None
        gamma, beta = affine(self.modulate, z, local, local_z, scale)
        return self.output(h[None] * (1 + gamma) + beta)


class GrowthHead(nn.Module):
    """Sampled trajectories built from a level, a growth rate and weekly changes in that growth (2026-12-07).

    Each member's path lives on log(count + 0.5) for counts and logit for proportions, anchored at the
    latest observed native value. Weeks at or before the newest context week (reconstruction labels)
    are free offsets from the anchor; the newest week's offset is the level. Future week k is
    level + g_1 + ... + g_k with g_k = g_0 + a_1 + ... + a_k: the network sets the current growth g_0
    and the changes a_k per member, so the latent noise moves growth rates and paths can keep rising,
    crest or rebound. A zero output (the initialization) is a flat forecast at the anchor.
    """
    def __init__(self, width, latent, local, horizons, blocks=0, turn_width=0., path_basis='acceleration',
                 weekly_noise=False, weekly_rho=0., learn_rho=False):
        super().__init__()
        self.turn_width = turn_width
        self.path_basis = path_basis
        self.past = sum(h <= 0 for h in horizons)
        self.future = sum(h > 0 for h in horizons)
        if list(horizons) != sorted(horizons) or (self.future and list(horizons)[self.past:] != list(range(1, self.future + 1))):
            raise ValueError('Growth paths need sorted horizons with consecutive future weeks 1, 2, ...')
        self.level = 0 not in horizons
        self.decoder = ModulatedDecoder(width, latent, local, blocks or 2)
        self.decoder.output = nn.Linear(width, self.past + self.level + (3 if turn_width else 1) + self.future)
        # Growth is summed twice into the path, so start near zero: a near-flat forecast at the anchor.
        nn.init.normal_(self.decoder.output.weight, std=.001)
        nn.init.zeros_(self.decoder.output.bias)
        if weekly_noise:
            # Keep the original decoder initialization and shared epidemic draw.
            self.noise_weights = nn.Parameter(torch.zeros(self.future, width))
            self.noise_bias = nn.Parameter(torch.full((self.future,), -2.))
            self.weekly_rho = weekly_rho
            if learn_rho:
                self.rho_weights = nn.Parameter(torch.zeros(1,width))
                self.rho_bias = nn.Parameter(torch.zeros(1))

    def weekly_draws(self, h, innovations):
        if hasattr(self,'rho_weights'):
            logits = F.linear(h[:,0], self.rho_weights, self.rho_bias)
            rho = .95 * torch.sigmoid(logits.squeeze(-1).transpose(1,2))
        elif self.weekly_rho:
            rho = h.new_tensor(self.weekly_rho)
        else:
            return innovations
        # Standardize before applying the context-dependent weekly scales.
        # The first shock and every subsequent shock have conditional variance one.
        scale = (1-rho.square()).sqrt()
        shocks = [innovations[:,:,0]]
        for eps in innovations[:,:,1:].unbind(2):
            shocks.append(rho*shocks[-1]+scale*eps)
        return torch.stack(shocks,dim=2)

    def forward(self, h, z, local_z, anchor):
        """h [N,1,L,T,W], anchor [N,T,L] on the log/logit path scale -> paths [M,N,H,T,L]."""
        raw = self.decoder(h, z, local_z)[:, :, 0].permute(0, 1, 4, 3, 2)  # [M,N,D,T,L]
        offsets = raw[:, :, :self.past + self.level]
        level = offsets[:, :, -1]
        changes = raw[:, :, self.past + self.level:]
        if self.turn_width:
            # Each draw chooses two slopes and a transition time, possibly outside the window.
            # Small weekly deviations allow a rebound or a holiday dip within either regime.
            before, after, time = changes[:, :, :3].split(1, dim=2)
            center = .5 + self.future / 2 + (self.future / 2 + 1) * torch.tanh(time)
            weeks = torch.arange(1, self.future + 1, device=h.device, dtype=h.dtype)
            gate = torch.sigmoid((weeks[:, None, None] - center) / self.turn_width)
            rates = torch.lerp(before, after, gate) + .2 * changes[:, :, 3:]
            future = level[:, :, None] + rates.cumsum(2)
        elif self.path_basis in ('levels', 'increments'):
            # Same first forecast, anchor, parameters and random draws as free acceleration.
            # A shared shift plus a lead-specific term predicts either level or weekly growth.
            shifts = changes[:, :, :1] + changes[:, :, 1:]
            future = level[:, :, None] + (shifts if self.path_basis == 'levels' else shifts.cumsum(2))
        else:
            rates = changes.cumsum(2)[:, :, 1:]
            future = level[:, :, None] + rates.cumsum(2)
        if hasattr(self, 'noise_weights'):
            # Context varies by location, target and issue. Only the future weeks receive shocks.
            logits = torch.nn.functional.linear(h[:, 0], self.noise_weights, self.noise_bias)
            sd = torch.sigmoid(logits.permute(0, 3, 2, 1))
            future = future + sd[None] * self.weekly_draws(h,torch.randn_like(future))
        paths = torch.cat((offsets[:, :, :self.past], future), 2).clamp(-12, 12)
        return anchor[None, :, None] + paths


def fair_crps_cells(samples, truth, mask):
    """Return masked native-unit scores [N,H,C,L]; samples [M,N,H,C,L]."""
    m = samples.shape[0]
    if m < 2:
        raise ValueError('Fair CRPS needs at least two independent members')
    samples = torch.where(mask.bool().unsqueeze(0), samples, 0)
    truth = torch.where(mask.bool(), truth, 0)
    ordered = samples.reshape(m, -1).sort(dim=0).values.reshape_as(samples)
    weights = (2 * torch.arange(m, device=samples.device) - m + 1).to(samples.dtype)
    spread = (ordered * weights.reshape(m, 1, 1, 1, 1)).sum(0) / (m * (m - 1))
    score = (samples - truth).abs().mean(0) - spread
    return score * mask


def fair_crps(samples, truth, mask):
    """Unweighted per-channel diagnostic; fitting uses explicit cell weights."""
    return fair_crps_cells(samples, truth, mask).sum((0, 1, 3)) / mask.sum((0, 1, 3)).clamp_min(1)


class Model(nn.Module):
    def __init__(self, lookback=8, horizons=(1, 2, 3, 4), width=64, latent=16, scale=None,
                 count_transform='raw', populations=None, geography=False, dynamics=False, input_scale=None,
                 encoder='mlp', heads='shared', decoder='legacy', ed_transform='linear', spatial='none',
                 noise='global', us_error='none', input_offset=None, head_sharing='shared',
                 annual_calendar=True, location_embedding=0, location_ids=None,
                 covariate_names=(), covariate_offset=None, covariate_scale=None, covariate_trained=None,
                 covariate_encoder='raw', coordinates=False, signal_features='none', direct_quantiles=False,
                 input_names=(), input_units=(), input_groups=(), target_names=(), target_units=(),
                 target_groups=(), target_input_indices=(), growth_anchor=False, decoder_blocks=0,
                 location_groups=None, bottleneck=0, reconstruct_inputs=False, latent_model='fixed', shared_wave='none',
                 predict_masked_signals=False, future_signal_covariates=None, season_context=False, holiday_calendar=False,
                 holiday_append=False, calendar_jitter=0, fixed_holidays=False, holiday_gain=0., holiday_relative=False,
                 turn_width=0., season_code=0, season_draw=False, adapter_width=0, pathogen_adapter=False,
                 pathogen_inputs=False, input_pathogen=None, season_trace='none', local_weeks=0, long_season=False,
                 empty_anchor='default', path_basis='acceleration', continuations='none', path_sizes=(),
                 weekly_noise=False, weekly_rho=0., learn_rho=False):
        super().__init__()
        input_names, input_units, input_groups = map(list, (input_names, input_units, input_groups))
        target_names, target_units, target_groups = map(list, (target_names, target_units, target_groups))
        target_input_indices = list(map(int, target_input_indices))
        if not input_names or not target_names:
            raise ValueError('Model needs named inputs and targets')
        if len(input_names) != len(input_units) or len(input_names) != len(input_groups):
            raise ValueError('Each input needs a unit and group')
        if len(target_names) != len(target_units) or len(target_names) != len(target_groups):
            raise ValueError('Each target needs a unit and group')
        if len(target_input_indices) != len(target_names) or any(i < 0 or i >= len(input_names) for i in target_input_indices):
            raise ValueError('Each target needs a valid input-history index')
        inputs, targets = len(input_names), len(target_names)
        if shared_wave not in ('none', 'instant', 'lagged', 'lagged_drift'):
            raise ValueError('Unknown shared-wave observation model')
        if shared_wave != 'none' and (sorted(target_units) != ['count', 'proportion'] or
                len(set(target_groups)) != 1 or decoder not in ('legacy', 'residual2') or
                heads != 'shared' or head_sharing != 'shared' or us_error != 'none' or
                growth_anchor or latent_model != 'fixed' or reconstruct_inputs or min(horizons) < 1):
            raise ValueError('Shared waves require one count/proportion pair, sampled shared heads, and positive horizons')
        self.config = dict(lookback=lookback, horizons=list(horizons), width=width, latent=latent,
                           shared_wave=shared_wave,
                           input_names=input_names, input_units=input_units, input_groups=input_groups,
                           target_names=target_names, target_units=target_units, target_groups=target_groups,
                           target_input_indices=target_input_indices,
                           growth_anchor=growth_anchor, decoder_blocks=decoder_blocks,
                           bottleneck=bottleneck, reconstruct_inputs=reconstruct_inputs, latent_model=latent_model)
        if latent_model not in ('fixed', 'cvae') or bottleneck < 0:
            raise ValueError('Unknown latent model or negative bottleneck')
        if latent_model == 'cvae' and decoder not in ('legacy', 'residual2'):
            raise ValueError('A conditional-VAE latent needs a sampled decoder')
        if decoder == 'growth' and (heads != 'shared' or head_sharing != 'shared' or us_error != 'none' or growth_anchor
                                    or shared_wave != 'none'):
            raise ValueError('Growth paths use one shared head without national noise, growth anchor or shared wave')
        if (encoder not in ('mlp', 'conv', 'multiscale_conv', 'gru', 'attention') or heads not in ('shared', 'state_us') or decoder not in ('legacy', 'residual2', 'quantile', 'quantile_small', 'growth')
                or spatial not in (*GEOGRAPHIC, 'none', 'pooled', 'national_broadcast', 'gated_pool', 'attention', 'state_attention', 'region_attention', 'pathogen_spatial', 'target_spatial', 'joint_location_target') or noise not in ('global', 'local')
                or us_error not in ('none', 'shared_factor') or head_sharing not in ('shared', 'pathogen', 'target')):
            raise ValueError('Unknown model architecture option')
        if decoder in ('quantile', 'quantile_small'):
            self.config['direct_quantiles'] = True
            if noise != 'global' or us_error != 'none':raise ValueError('Direct quantiles cannot add sampled output noise')
        if min(lookback, width, latent) < 1:
            raise ValueError('Model dimensions must be positive')
        if count_transform not in COUNT_TRANSFORMS:
            raise ValueError('Unknown count transform')
        if ed_transform not in ED_TRANSFORMS:
            raise ValueError('Unknown ED transform')
        if (count_transform != 'raw' or geography) and not populations:
            raise ValueError('Population metadata required')
        if populations and any(not torch.isfinite(torch.tensor(float(v))) or float(v) <= 0 for v in populations.values()):
            raise ValueError('Populations must be finite and positive')
        self.config.update(count_transform=count_transform, populations=populations,
                           geography=geography, coordinates=coordinates, dynamics=dynamics, encoder=encoder, heads=heads, decoder=decoder,
                           ed_transform=ed_transform, spatial=spatial, noise=noise, us_error=us_error,
                           head_sharing=head_sharing, annual_calendar=annual_calendar,
                           location_embedding=location_embedding, location_ids=location_ids or list(populations or {}),
                           season_context=bool(season_context), holiday_calendar=bool(holiday_calendar),
                           turn_width=turn_width, season_code=season_code, season_draw=season_draw,
                           holiday_append=bool(holiday_append), calendar_jitter=int(calendar_jitter), fixed_holidays=bool(fixed_holidays))
        if spatial in ('state_attention', 'region_attention'):
            if not location_groups or any(loc not in location_groups for loc in self.config['location_ids']):
                raise ValueError('Grouped attention requires an explicit group for every location')
            self.config['location_groups'] = dict(location_groups)
        covariate_names = list(covariate_names)
        if len(set(covariate_names)) != len(covariate_names):
            raise ValueError('Covariate names must be unique')
        if covariate_encoder not in ('raw', 'smooth', 'summary', 'shared', 'growth'):
            raise ValueError('Unknown covariate encoder')
        if signal_features not in ('none', 'multiscale', 'smooth_multiscale'):
            raise ValueError('Unknown signal features')
        self.config['signal_features'] = signal_features
        self.config['covariate_encoder'] = covariate_encoder
        self.config['covariate_names'] = covariate_names
        self.register_buffer('input_scale', self._per_location(input_scale, inputs, 1.))
        if ed_transform == 'logit':
            self.register_buffer('input_offset', self._per_location(input_offset, inputs, 0.))
        self.register_buffer('scale', self._per_location(scale, targets, 1.))
        if empty_anchor != 'default':
            if decoder not in ('quantile', 'growth') or empty_anchor not in ('ed', 'scale') or scale is None:
                raise ValueError('Alternative admission anchors require quantiles or growth and fitted scales')
            self.config['empty_anchor'] = empty_anchor
            self.admissions = [i for i, unit in enumerate(target_units) if unit == 'count']
            self.ed_targets = []
            for i in self.admissions:
                matches = [j for j, unit in enumerate(target_units)
                           if unit == 'proportion' and target_groups[j] == target_groups[i]]
                if len(matches) != 1:
                    raise ValueError('Expected one ED share for each admission target')
                self.ed_targets.append(matches[0])
        if covariate_names:
            self.register_buffer('covariate_offset', self._per_covariate(covariate_offset, len(covariate_names), 0.))
            self.register_buffer('covariate_scale', self._per_covariate(covariate_scale, len(covariate_names), 1.))
            trained = self._per_covariate(covariate_trained, len(covariate_names), 1.).bool()
            self.register_buffer('covariate_trained', trained)
        else:
            self.covariate_offset = torch.empty(0, 1)
            self.covariate_scale = torch.empty(0, 1)
            self.covariate_trained = torch.empty(0, 1, dtype=torch.bool)
        self.config['scale'] = self.scale.tolist()
        self.config['input_scale'] = self.input_scale.tolist()
        if ed_transform == 'logit':
            self.config['input_offset'] = self.input_offset.tolist()
        self.config['covariate_offset'] = self.covariate_offset.tolist()
        self.config['covariate_scale'] = self.covariate_scale.tolist()
        self.config['covariate_trained'] = self.covariate_trained.tolist()
        temporal = {'multiscale_conv': MultiscaleEncoder, 'gru': RecurrentEncoder, 'attention': AttentionEncoder}.get(encoder, TemporalEncoder)
        fields_per_cell = 2  # value and availability
        extra_width = 3 * annual_calendar * (1 + bool(holiday_append)) + 2 * geography + 5 * inputs * dynamics + location_embedding + 8 * bool(season_context)
        if signal_features != 'none':
            extra_width += 18 * (inputs + len(covariate_names))
        compact_covariates = bool(covariate_names) and covariate_encoder in ('summary', 'shared', 'growth')
        if compact_covariates:
            self.covariate_encoder = CovariateEncoder(lookback, covariate_encoder)
            extra_width += 6 * len(covariate_names)
        context_fields = inputs * fields_per_cell + (0 if compact_covariates else 2 * len(covariate_names))
        self.context = nn.Sequential(nn.Linear((lookback * context_fields if encoder == 'mlp' else width) + extra_width, width),
                                     nn.SiLU(), nn.Linear(width, width))
        self.focal = (nn.Sequential(nn.Linear(lookback * fields_per_cell, width), nn.SiLU(), nn.Linear(width, width))
                      if encoder == 'mlp' else temporal(fields_per_cell, width))
        if encoder != 'mlp':
            self.temporal_context = temporal(context_fields, width)
        self.source = nn.Embedding(targets, width)
        self.horizon = nn.Linear(1, width)
        self.norm = nn.LayerNorm(width)
        if location_embedding:
            if not self.config['location_ids']:
                raise ValueError('Location embeddings require ordered location IDs')
            self.location_id = nn.Embedding(len(self.config['location_ids']), location_embedding)
        if head_sharing == 'shared':
            self.output_groups = [list(range(targets))]
        elif head_sharing == 'pathogen':
            labels = list(dict.fromkeys(target_groups))
            self.output_groups = [[i for i, group in enumerate(target_groups) if group == label] for label in labels]
        else:
            self.output_groups = [[c] for c in range(targets)]
        local = LOCAL_LATENT if noise == 'local' else 0
        if shared_wave != 'none':
            from .shared_wave import SharedWave
            self.wave = SharedWave(width, latent, local, decoder, decoder_blocks, shared_wave)
        elif decoder == 'growth':
            if holiday_gain:
                self.config.update(holiday_gain=holiday_gain,holiday_relative=holiday_relative)
                self.holiday_offsets = nn.Parameter(torch.zeros(2,targets))
            if path_basis != 'acceleration':
                self.config['path_basis'] = path_basis
            if weekly_noise:
                self.config['weekly_noise'] = True
                if weekly_rho:
                    self.config['weekly_rho'] = weekly_rho
                if learn_rho:
                    self.config['learn_rho'] = True
            self.growth_head = GrowthHead(width, latent, local, list(horizons), decoder_blocks, turn_width,
                                          path_basis, weekly_noise, weekly_rho, learn_rho)
        else:
            self.output_heads = nn.ModuleList([ForecastHead(width, latent, local, decoder, decoder_blocks) for _ in self.output_groups])
        if heads == 'state_us':
            self.us_output_heads = nn.ModuleList([ForecastHead(width, latent, local, decoder, decoder_blocks) for _ in self.output_groups])
        if coordinates:
            self.coordinate_project = nn.Linear(3, width, bias=False)
        if spatial in GEOGRAPHIC:
            self.geographic_message = GeographicMessage(width, spatial)
        if spatial == 'pooled':
            self.national_context = nn.Linear(2 * width, width)
        elif spatial in ('national_broadcast', 'gated_pool'):
            self.pooled_message = PooledMessage(width, spatial)
        elif spatial not in ('none', *GEOGRAPHIC):
            self.spatial = SpatialBlock(width)
        if spatial in ('pathogen_spatial', 'target_spatial', 'joint_location_target'):
            if spatial == 'pathogen_spatial':
                labels = list(dict.fromkeys(target_groups))
                remote_groups = [[i for i, group in enumerate(input_groups) if group == label] for label in labels]
                target_remote = [labels.index(group) for group in target_groups]
            else:
                remote_groups = [[index] for index in target_input_indices]
                target_remote = list(range(targets))
            if not remote_groups or len({len(group) for group in remote_groups}) != 1 or not remote_groups[0]:
                raise ValueError('Spatial target groups need the same nonzero number of input histories')
            self.config['remote_groups'] = remote_groups
            self.config['target_remote'] = target_remote
            scope_channels = len(remote_groups[0])
            self.remote = (nn.Sequential(nn.Linear(lookback * scope_channels * fields_per_cell, width), nn.SiLU(), nn.Linear(width, width))
                           if encoder == 'mlp' else temporal(scope_channels * fields_per_cell, width))
            self.remote_identity = nn.Embedding(len(remote_groups), width)
            if covariate_names:
                covariate_width = len(covariate_names) * (6 if compact_covariates else 2 * lookback)
                self.remote_covariates = nn.Sequential(nn.Linear(covariate_width, width), nn.SiLU(),
                                                       nn.Linear(width, width))
            if geography or location_embedding:
                self.remote_geo = nn.Linear(2 * geography + location_embedding, width)
        if us_error == 'shared_factor':
            self.national_scale = nn.Parameter(softplus_inverse(.1).expand(targets).clone())
        if local_weeks:
            self.config.update(local_weeks=local_weeks, long_season=long_season)
        if season_code:
            # Share the inferred state across locations. The encoder sees histories after
            # training-time masking, before local or national spatial exchange.
            if season_trace == 'none':
                self.season_encoder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16), nn.SiLU())
                self.season_project = nn.Sequential(nn.Linear(32, season_code), nn.Tanh())
                self.season_message = nn.Linear(season_code, width, bias=False)
            else:
                self.config['season_trace'] = season_trace
                # Match the initial forecast and subsequent training draws of the no-message arm.
                with torch.random.fork_rng(devices=[]):
                    self.season_encoder = RecurrentEncoder(6 * inputs, 16)
                    self.season_project = nn.Sequential(nn.Linear(16, season_code), nn.Tanh())
                    self.season_message = nn.Linear(season_code, width, bias=False)
                    nn.init.zeros_(self.season_message.weight)
            if season_draw:
                self.season_log_scale = nn.Linear(season_code, season_code)
                nn.init.zeros_(self.season_log_scale.weight)
                nn.init.zeros_(self.season_log_scale.bias)
        # Autoencoder options (2026-10-24). `bottleneck`: the per-location, per-target
        # representation passes through a linear code of this size before the horizon
        # decoder. `reconstruct_inputs`: a head rebuilds every input history (all lookback
        # weeks, model space) from the location's code; training adds its loss.
        code = bottleneck or width
        if bottleneck:
            self.bottleneck_down = nn.Linear(width, bottleneck)
            self.bottleneck_up = nn.Linear(bottleneck, width)
        if reconstruct_inputs:
            self.reconstruct = nn.Sequential(nn.Linear(code, width), nn.SiLU(), nn.Linear(width, lookback * inputs))
        # Conditional VAE latent (2026-10-24): the episode latent is drawn from a prior
        # learned from the pooled history representation; in training a posterior that
        # also sees the future labels gives codes for reconstruction, tied to the prior by KL.
        if latent_model == 'cvae':
            self.prior_net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * latent))
            self.future_encoder = nn.Sequential(nn.Linear(2 * len(horizons) * targets, width), nn.SiLU(), nn.Linear(width, width))
            self.posterior_net = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 2 * latent))
            for net in (self.prior_net, self.posterior_net):
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
        if predict_masked_signals:
            self.config['predict_masked_signals'] = True
            # Preserve initialization and subsequent forecast draws for matched controls.
            with torch.random.fork_rng(devices=[]):
                self.masked_signal_head = nn.Linear(width, lookback * (inputs + len(covariate_names)))
        if future_signal_covariates is not None:
            self.config['future_signal_covariates'] = list(future_signal_covariates)
            self.future_signal_covariate_indices = [covariate_names.index(name) for name in future_signal_covariates]
            self.future_signal_horizons = sum(h > 0 for h in horizons)
            self.future_signal_count = targets + len(future_signal_covariates)
            # The native parameters and training RNG are identical to the no-head arm.
            with torch.random.fork_rng(devices=[]):
                self.future_signal_head = nn.Linear(width, self.future_signal_horizons * self.future_signal_count)
        if pathogen_inputs:
            if covariate_names or not set(target_groups) <= set(input_groups):
                raise ValueError('Need matching input and target pathogens without covariates')
            if input_pathogen is None and (decoder != 'quantile' or calendar_jitter):
                raise ValueError('Joint pathogen masking requires direct quantiles without random date shifts')
            if input_pathogen is not None and input_pathogen not in target_groups:
                raise ValueError('The selected pathogen must have prediction targets')
            self.config.update(pathogen_inputs=True, input_pathogen=input_pathogen)
            labels = [input_pathogen] if input_pathogen is not None else list(dict.fromkeys(target_groups))
            self.pathogen_channels = [[i for i, g in enumerate(target_groups) if g == label] for label in labels]
            self.register_buffer('other_inputs', torch.tensor([[g != label for g in input_groups]
                                                               for label in labels]), persistent=False)
        if adapter_width:
            self.config.update(adapter_width=adapter_width, pathogen_adapter=pathogen_adapter)
            # Use the same initial forecast and RNG stream as the shared model. No biases,
            # so tripling the shared width exactly matches three pathogen-specific updates.
            labels = list(dict.fromkeys(target_groups)) if pathogen_adapter else ['all']
            self.adapter_ids = [labels.index(g) for g in target_groups] if pathogen_adapter else [0] * targets
            self.adapters = nn.ModuleList()
            with torch.random.fork_rng(devices=[]):
                for _ in labels:
                    block = nn.Sequential(nn.Linear(width, adapter_width, bias=False), nn.SiLU(),
                                          nn.Linear(adapter_width, width, bias=False))
                    nn.init.zeros_(block[-1].weight)
                    self.adapters.append(block)

        if continuations != 'none':
            from .continuations import Continuations
            self.config.update(continuations=continuations,path_sizes=path_sizes)
            self.continuations = Continuations(continuations,path_sizes,location_ids,populations,width)

    @staticmethod
    def _per_location(value, count, default):
        if value is None:
            return torch.full((count, 1), float(default))
        tensor = torch.as_tensor(value).float()
        if tensor.ndim == 1:
            tensor = tensor[:, None]
        if tensor.ndim != 2 or tensor.shape[0] != count:
            raise ValueError(f'Per-location scales must be [{count}] or [{count}, locations], got {tuple(tensor.shape)}')
        return tensor.contiguous()

    @staticmethod
    def _per_covariate(value, count, default):
        if value is None:
            return torch.full((count, 1), float(default))
        tensor = torch.as_tensor(value).float()
        if tensor.ndim == 1:
            tensor = tensor[:, None]
        if tensor.ndim != 2 or tensor.shape[0] != count:
            raise ValueError(f'Covariate statistics must be [{count}] or [{count}, locations], got {tuple(tensor.shape)}')
        return tensor.contiguous()

    def missing_admission_level(self, raw, seen, last):
        """Admission counts in native units. Apply the same visibility masks as the encoder."""
        fraction = raw.new_full((), .2)
        if self.config['empty_anchor'] == 'ed':
            ed = self.ed_targets
            indices = [self.config['target_input_indices'][j] for j in ed]
            latest = raw[:, :, indices].gather(1, last[:, None, ed]).squeeze(1)
            fraction = torch.where(seen[:, :, ed].any(1),
                                   (latest / self.scale[ed]).clamp(.02, 2.), fraction)
        return fraction * self.scale[self.admissions]

    def local_noise_scales(self):
        return {name: float(F.softplus(value.detach())) for name, value in self.named_parameters() if name.endswith('local_scale')}

    def forward(self, x=None, calendar=None, members=8, z=None, locations=None, local_z=None, national_z=None,
                covariates=None, *, values=None, available=None, hide=None, future=None, exclude_years=None):
        """Native samples [member, episode, output week, component target, location].

        Either pass a pre-packed `x` [N,P,C,2,L] (value, availability), or pass
        `values`/`available` and let this wrapper pack them. Training only: `hide` [N,P,C,L]
        removes input cells (masked autoencoding; the reconstruction target keeps them), and
        `future` = (labels [N,H,T,L], mask) draws a conditional-VAE latent from the posterior.
        """
        if x is None:
            if values is None or available is None:
                raise ValueError('Provide either a packed x tensor, or values and available')
            x = torch.stack((values, available.bool().to(values.dtype)), dim=3)
        if self.config.get('input_pathogen') is not None:
            # One component per disease. Apply the mask before the usual single pass so
            # dates, dropout and trajectory draws follow the same RNG order in both arms.
            other = self.other_inputs[0][None, None, :, None]
            hide = other if hide is None else other | hide.bool()
        elif self.config.get('pathogen_inputs'):
            # Direct heads ignore z. Draw once to preserve the control's training RNG stream.
            if z is None:
                z = torch.randn(members, x.shape[0], self.config['latent'], device=x.device)
            parts, order = [], []
            for channels, other in zip(self.pathogen_channels, self.other_inputs):
                blocked = other[None, None, :, None]
                if hide is not None:
                    blocked = blocked | hide.bool()
                result = self._forward(x, calendar, members=members, z=z, locations=locations, hide=blocked)
                parts.append(result[:, :, :, channels])
                order.extend(channels)
            return torch.cat(parts, 3)[:, :, :, [order.index(i) for i in range(len(order))]]
        return self._forward(x, calendar, members=members, z=z, locations=locations,
                              local_z=local_z, national_z=national_z, covariates=covariates, hide=hide, future=future, exclude_years=exclude_years)

    def masked_signal_prediction(self, values, available, calendar, locations, covariates, masked_signals):
        """Predict hidden input histories from a separate shared-context pass.

        `masked_signals` selects entire signals per episode, across all ages and locations.
        The target values and masks stay separate from the context and its derived features.
        """
        x = torch.stack((values, available.to(values.dtype)), dim=3)
        return self._forward(x, calendar, locations=locations, covariates=covariates, masked_signals=masked_signals)

    def future_signal_predictions(self, values, available, calendar, locations, covariates):
        """Point predictions at positive horizons, using only the provided histories."""
        x = torch.stack((values, available.to(values.dtype)), dim=3)
        return self._forward(x, calendar, locations=locations, covariates=covariates, predict_future_signals=True)

    def future_signal_labels(self, targets, covariates, locations):
        """Put past-fit labels in the same normalized units as their input histories."""
        channels = range(len(self.config['target_names']))
        population = targets.new_tensor([self.config['populations'][location] for location in locations])
        normalized = self._model_space(targets, population, channels)
        return torch.cat((normalized, self.future_signal_covariate_space(covariates)), dim=2)

    def future_signal_covariate_space(self, covariates):
        indices = self.future_signal_covariate_indices
        if not indices:
            return covariates
        return signed_log((covariates - self.covariate_offset[indices]) / self.covariate_scale[indices])

    def _model_space(self, y, population, channels):
        """Target labels [N,H,T,L] in the normalized model space of their input histories."""
        config = self.config
        indices = [config['target_input_indices'][c] for c in channels]
        out = torch.zeros_like(y)
        for k, (c, i) in enumerate(zip(channels, indices)):
            if config['target_units'][c] == 'count':
                v = transform_counts(y[:, :, k], population, config['count_transform'])
            else:
                v = transform_proportions(y[:, :, k], config['ed_transform'])
                if hasattr(self, 'input_offset'):
                    v = v - self.input_offset[i]
            out[:, :, k] = v / self.input_scale[i]
        return out

    def _forward(self, x, calendar, members=8, z=None, locations=None, local_z=None, national_z=None,
                 covariates=None, hide=None, future=None, masked_signals=None, predict_future_signals=False, exclude_years=None,
                 source_context=False):
        n, p, c, _, l = x.shape
        config = self.config
        targets = len(config['target_names'])
        if c != len(config['input_names']):
            raise ValueError(f'Model expects {len(config["input_names"])} input signals, got {c}')
        if config['heads'] == 'state_us' and (locations is None or len(locations) != l):
            raise ValueError('Separate heads require ordered location IDs')
        mask = x[:, :, :, 1, :]
        valid = mask.bool()
        raw = torch.where(valid, x[:, :, :, 0, :], 0)
        population = None
        if config['count_transform'] != 'raw' or config['geography']:
            if locations is None or len(locations) != l:
                raise ValueError('Provide ordered location IDs for population metadata')
            population = x.new_tensor([config['populations'][loc] for loc in locations])
        input_scale = self.input_scale
        offset = getattr(self, 'input_offset', None)
        if input_scale.shape[-1] not in (1, l):
            raise ValueError(f'Input scale holds {input_scale.shape[-1]} locations, not {l}')
        transformed = torch.zeros_like(raw)
        count_inputs = [i for i, unit in enumerate(config['input_units']) if unit == 'count']
        proportion_inputs = [i for i, unit in enumerate(config['input_units']) if unit == 'proportion']
        if count_inputs:
            transformed[:, :, count_inputs] = transform_counts(raw[:, :, count_inputs], population, config['count_transform'])
        if proportion_inputs:
            transformed[:, :, proportion_inputs] = transform_proportions(raw[:, :, proportion_inputs], config['ed_transform'])
        if offset is not None:
            transformed = transformed - offset[None, None, :, :]
        values = torch.where(valid, transformed / input_scale[None, None, :, :], 0)
        if source_context:
            # Historical sources are already scaled separately, with missing cells masked.
            values = raw
        clean = (values, valid)
        if masked_signals is not None:
            hidden_inputs = masked_signals[:, None, :c, None]
            hide = hidden_inputs if hide is None else hide | hidden_inputs
        if hide is not None:
            valid = valid & ~hide.bool()
            mask = valid.to(mask.dtype)
            values = torch.where(valid, values, 0)
        if config.get('local_weeks'):
            # Retain only observations visible at this issuance, including training-time masks.
            if config['long_season']:
                season_values, season_mask = values, mask
            valid = valid & (torch.arange(p, device=x.device) >= p - config['local_weeks'])[None, :, None, None]
            raw = torch.where(valid, raw, 0.)
            mask = valid.to(mask.dtype)
            values = torch.where(valid, values, 0.)
        fields = torch.stack([values, mask], dim=-1)
        fpc = fields.shape[-1]
        cov_fields = cov_summary = None
        k = len(config['covariate_names'])
        if k:
            expected = (n, p, k, 2, l)
            if covariates is None or tuple(covariates.shape) != expected:
                raise ValueError(f'Model expects covariates {expected}')
            cov_available = covariates[:, :, :, 1].bool() & self.covariate_trained[None, None]
            if self.covariate_scale.shape[-1] not in (1, l):
                raise ValueError(f'Covariate scale holds {self.covariate_scale.shape[-1]} locations, not {l}')
            cov_values = (covariates[:, :, :, 0] - self.covariate_offset[None, None]) / self.covariate_scale[None, None]
            cov_values = torch.where(cov_available, cov_values, 0)
            kind = config['covariate_encoder']
            if masked_signals is not None:
                clean_cov = (cov_values if kind == 'raw' else signed_log(cov_values), cov_available)
                cov_available = cov_available & ~masked_signals[:, None, c:, None]
                cov_values = torch.where(cov_available, cov_values, 0)
            feature_cov_values = signed_log(cov_values)
            feature_cov_available = cov_available
            if kind != 'raw':
                cov_values = signed_log(cov_values)
            if kind == 'smooth':
                cov_values, cov_available = trailing_mean(cov_values, cov_available)
            if kind == 'growth':
                # Log of raw values, floored at 10% of the training-only SD (no zero/negative logs).
                raw_cov = covariates[:, :, :, 0].clamp_min(0)
                if masked_signals is not None:
                    raw_cov = torch.where(cov_available, raw_cov, 0)
                log_cov = torch.log(raw_cov + .1 * self.covariate_scale[None, None])
                cov_summary = self.covariate_encoder(cov_values, cov_available, log_cov)
            elif kind in ('summary', 'shared'):
                cov_summary = self.covariate_encoder(cov_values, cov_available)
            else:
                cov_fields = torch.stack((cov_values, cov_available.to(cov_values.dtype)), -1)
        elif covariates is not None and covariates.shape[2]:
            raise ValueError('Model was fitted without covariates')
        if config['encoder'] == 'mlp':
            pieces = [fields.permute(0, 3, 1, 2, 4).reshape(n, l, -1)]
            if cov_fields is not None:
                pieces.append(cov_fields.permute(0, 3, 1, 2, 4).reshape(n, l, -1))
            context = torch.cat(pieces, -1)
        else:
            pieces = [fields.permute(0, 3, 2, 4, 1).reshape(n * l, c * fpc, p)]
            if cov_fields is not None:
                pieces.append(cov_fields.permute(0, 3, 2, 4, 1).reshape(n * l, 2 * k, p))
            context = self.temporal_context(torch.cat(pieces, 1)).reshape(n, l, -1)
        extras, geo_features = [], []
        if config['signal_features'] != 'none':
            smooth_features = config['signal_features'] == 'smooth_multiscale'
            extras.append(multiscale_features(values, valid, smooth_features))
            if k:
                extras.append(multiscale_features(feature_cov_values, feature_cov_available, smooth_features))
        if cov_summary is not None:
            extras.append(cov_summary)
        if config['annual_calendar']:
            if calendar.shape[-1] != 3:
                raise ValueError('Calendar requires annual phase and Christmas timing')
            real_date = calendar
            if self.training and config.get('calendar_jitter'):
                calendar = jitter_calendar(calendar, config['calendar_jitter'])
            if config.get('continuations'):
                if list(locations)!=config['location_ids']:
                    raise ValueError('Mismatched continuation library locations')
                path_context = self.continuations(raw,valid,calendar,exclude_years)
            if config.get('holiday_calendar'):
                calendar = holiday_features(calendar)
            elif config.get('holiday_append'):
                holidays = holiday_features(real_date if config.get('fixed_holidays') else calendar)
                calendar = torch.cat((calendar, holidays), -1)
            extras.append(calendar[:, None, :].expand(-1, l, -1))
        if config['geography']:
            geo = torch.stack(((population / 100000).log(), x.new_tensor([loc == 'US' for loc in locations])), -1)
            geo_features.append(geo[None].expand(n, -1, -1))
        if config['location_embedding']:
            ids = torch.tensor([config['location_ids'].index(loc) for loc in locations], device=x.device)
            geo_features.append(self.location_id(ids)[None].expand(n, -1, -1))
        extras.extend(geo_features)
        if config.get('long_season'):
            # Same MLP parameters, calendar draw and geography as the local pass.
            history = torch.stack([season_values, season_mask], -1).permute(0, 3, 1, 2, 4).reshape(n, l, -1)
            pieces = [history, *extras]
            if config['dynamics']:
                pieces.append(recent_dynamics(season_values, season_mask).permute(0, 2, 1))
            season_context = self.context(torch.cat(pieces, -1))
        if config['dynamics']:
            extras.append(recent_dynamics(values, mask).permute(0, 2, 1))
        if config.get('season_context'):
            extras.append(season_context_features(values, valid, config['target_input_indices'][0], locations))
        context = self.context(torch.cat([context, *extras], -1))
        if config.get('continuations'):
            context = context + path_context
        if predict_future_signals:
            return self.future_signal_head(context).reshape(n, l, self.future_signal_horizons,
                                                           self.future_signal_count).permute(0, 2, 3, 1)
        if masked_signals is not None:
            rebuilt = self.masked_signal_head(context).reshape(n, l, p, c + k).permute(0, 2, 3, 1)
            truth, observed = (torch.cat(a, dim=2) for a in zip(clean, clean_cov)) if k else clean
            return rebuilt, truth, observed & masked_signals[:, None, :, None]
        target_fields = fields[:, :, config['target_input_indices']]
        if config['encoder'] == 'mlp':
            focal = self.focal(target_fields.permute(0, 3, 2, 1, 4).reshape(n, l, targets, p * fpc))
        else:
            focal = self.focal(target_fields.permute(0, 3, 2, 4, 1).reshape(n * l * targets, fpc, p)).reshape(n, l, targets, -1)
        if config['coordinates']:
            coordinates = context.new_tensor([[*COORDINATES.get(loc, [0., 0.]), float(loc != 'US')] for loc in locations])
            coordinates[:, :2] /= 180
            context = context + self.coordinate_project(coordinates)[None]
        if config.get('season_code'):
            if config.get('season_trace', 'none') != 'none':
                trace = weekly_state_summary(values, valid, locations)
                if config['season_trace'] == 'average':
                    trace = trace.mean(-1, keepdim=True).expand_as(trace)
                season = self.season_project(self.season_encoder(trace))
            else:
                state = self.season_encoder(season_context if config.get('long_season') else context)
                observed = season_mask.bool() if config.get('long_season') else valid
                keep = observed.any(dim=(1, 2)) & valid.new_tensor([loc != 'US' for loc in locations])
                weights = keep.to(state.dtype) / keep.sum(1, keepdim=True).clamp_min(1)
                mean = (state * weights[..., None]).sum(1)
                variance = ((state - mean[:, None]).square() * weights[..., None]).sum(1)
                season = self.season_project(torch.cat((mean, variance), dim=-1))
            context = context + self.season_message(season)[:, None]
        if config['spatial'] in (*GEOGRAPHIC, 'pooled', 'national_broadcast', 'gated_pool', 'attention', 'state_attention', 'region_attention'):
            observed = valid.any(dim=(1, 2))
            if k:
                observed = observed | cov_available.any(dim=(1, 2))
        if config['spatial'] in GEOGRAPHIC:
            context = self.geographic_message(context, observed, locations, config['populations'])
        if config['spatial'] == 'pooled':
            national = pooled_context(context, observed, locations)
            context = context + self.national_context(national)[:, None]
        if config['spatial'] in ('national_broadcast', 'gated_pool'):
            context = self.pooled_message(context, observed, locations)
        if config['spatial'] == 'attention':
            context = self.spatial(context, observed)
        if config['spatial'] in ('state_attention', 'region_attention'):
            context = grouped_attention(self.spatial, context, observed, locations, config['location_groups'])
        h = context[:, :, None, :] + focal + self.source.weight[None, None, :, :]
        if config['spatial'] in ('pathogen_spatial', 'target_spatial', 'joint_location_target'):
            scope = config['spatial']
            groups = config['remote_groups']
            remote_covariates = None
            if k:
                cov_input = (cov_summary if cov_summary is not None else
                             cov_fields.permute(0, 3, 1, 2, 4).reshape(n, l, -1))
                remote_covariates = self.remote_covariates(cov_input)
                remote_covariates = torch.where(cov_available.any(dim=(1, 2))[..., None], remote_covariates, 0)
            tokens = []
            for gi, channels in enumerate(groups):
                f = fields[:, :, channels]
                remote_input = (f.permute(0, 3, 1, 2, 4).reshape(n, l, -1) if config['encoder'] == 'mlp'
                                else f.permute(0, 3, 2, 4, 1).reshape(n * l, len(channels) * fpc, p))
                token = self.remote(remote_input).reshape(n, l, -1)
                token = token + self.remote_identity.weight[gi]
                if remote_covariates is not None:
                    token = token + remote_covariates
                if geo_features:
                    token = token + self.remote_geo(torch.cat(geo_features, -1))
                tokens.append(token)
            remote = torch.stack(tokens, 2)  # N,L,group,W
            observed = torch.stack([valid[:, :, channels].any(dim=(1, 2)) for channels in groups], -1)
            if k:
                observed = observed | cov_available.any(dim=(1, 2))[..., None]
            if scope == 'joint_location_target':
                remote = self.spatial(remote.reshape(n, l * len(groups), -1), observed.reshape(n, -1)).reshape_as(remote)
            else:
                remote = self.spatial(remote.permute(0, 2, 1, 3).reshape(n * len(groups), l, -1),
                                      observed.permute(0, 2, 1).reshape(n * len(groups), l)).reshape(n, len(groups), l, -1).permute(0, 2, 1, 3)
            h = h + remote[:, :, config['target_remote']]
        if config.get('adapter_width'):
            update = (torch.stack([self.adapters[j](h[:, :, i]) for i, j in enumerate(self.adapter_ids)], 2)
                      if config['pathogen_adapter'] else self.adapters[0](h))
            h = h + update
        if config.get('bottleneck') or config.get('reconstruct_inputs'):
            code = self.bottleneck_down(h) if config.get('bottleneck') else h
            if config.get('bottleneck'):
                h = self.bottleneck_up(code)
            if config.get('reconstruct_inputs'):
                rebuilt = self.reconstruct(code.mean(2)).reshape(n, l, p, c).permute(0, 2, 3, 1)
                self.last_reconstruction = (rebuilt, *clean)
        if source_context:
            return self.norm(h)
        pooled = h.mean((1, 2))
        wave_context = h.mean(2)
        growth_context = h
        offsets = x.new_tensor(config['horizons']).reshape(-1, 1) / 4
        h = self.norm(h[:, None, :, :, :] + self.horizon(offsets)[None, :, None, None, :])
        if z is None:
            z = torch.randn(members, n, config['latent'], device=x.device)
        if config.get('season_draw'):
            size = config['season_code']
            scale = self.season_log_scale(season).clamp(-2, 2).exp()
            z = torch.cat((season[None] + scale[None] * z[..., :size], z[..., size:]), dim=-1)
        if config.get('latent_model') == 'cvae':
            # The given or drawn z are standard-normal draws, shifted and scaled by the
            # learned prior, or by the posterior when future labels are given.
            prior_mean, prior_log_sd = self.prior_net(pooled).clamp(-5, 3).chunk(2, -1)
            mean, log_sd = prior_mean, prior_log_sd
            if future is not None:
                y, y_mask = future
                channels = list(range(y.shape[2]))
                y_mask = y_mask.bool()
                encoded = torch.where(y_mask, self._model_space(y, population, channels), 0)
                cells = torch.stack((encoded, y_mask.to(encoded.dtype)), -1).permute(0, 3, 1, 2, 4).reshape(n, l, -1)
                summary = self.future_encoder(cells).mean(1)
                mean, log_sd = self.posterior_net(torch.cat((pooled, summary), -1)).clamp(-5, 3).chunk(2, -1)
                self.last_kl = (prior_log_sd - log_sd + ((2 * log_sd).exp() + (mean - prior_mean) ** 2)
                                / (2 * (2 * prior_log_sd).exp()) - .5).sum(-1)
            z = mean[None] + log_sd.exp()[None] * z
        if config['noise'] == 'local':
            if local_z is None:
                local_z = torch.randn(z.shape[0], n, l, LOCAL_LATENT, device=x.device)
            if local_z.shape != (z.shape[0], n, l, LOCAL_LATENT):
                raise ValueError('Local latent must have shape [members, episodes, locations, 4]')

        if config['decoder'] == 'growth':
            indices = config['target_input_indices']
            seen = valid[:, :, indices]
            last = (seen * torch.arange(1, p + 1, device=x.device)[None, :, None, None]).argmax(1)
            latest = raw[:, :, indices].gather(1, last[:, None]).squeeze(1)  # native [N,T,L]
            anchor = torch.zeros_like(latest)
            for c, unit in enumerate(config['target_units']):
                if unit == 'count':
                    level = torch.where(seen[:, :, c].any(1), latest[:, c].clamp_min(0), 0)
                    anchor[:, c] = torch.log(level + .5)
                else:
                    level = torch.where(seen[:, :, c].any(1), latest[:, c], .001)
                    anchor[:, c] = torch.logit(level.clamp(*ED_BOUNDS))
            if config.get('empty_anchor'):
                # Absent histories formerly started every location at zero.
                # Keep any actual report, including zero, at its own log level.
                counts = self.admissions
                fallback = self.missing_admission_level(raw, seen, last)
                anchor[:, counts] = torch.where(seen[:, :, counts].any(1), anchor[:, counts],
                                                 torch.log(fallback + .5))
            paths = self.growth_head(self.norm(growth_context)[:, None], z, local_z, anchor)
            if config.get('holiday_gain'):
                # Anchor dates vary with the actual gaps and training masks. Use
                # the unjittered issue calendar. Reconstruction remains unchanged.
                effect = holiday_shift(real_date,config['horizons'],seen,last,
                                       self.holiday_offsets*config['holiday_gain'],config['holiday_relative'])
                paths = paths + effect[None]
            result = torch.empty_like(paths)
            for c, unit in enumerate(config['target_units']):
                result[:, :, :, c] = ((paths[:, :, :, c].exp() - .5).clamp_min(0) if unit == 'count'
                                      else torch.sigmoid(paths[:, :, :, c]))
            return result
        if config.get('shared_wave', 'none') != 'none':
            indices = config['target_input_indices']
            return self.wave(wave_context, z, local_z, raw[:, :, indices], valid[:, :, indices],
                             config['horizons'], config['target_units'])

        def decode(heads, context=h):
            outputs = [head(context[:, :, :, group], z, local_z)
                       for head, group in zip(heads, self.output_groups)]
            order = [channel for group in self.output_groups for channel in group]
            return torch.cat(outputs, -2)[..., [order.index(c) for c in range(targets)], :]
        delta = decode(self.output_heads)
        if config['heads'] == 'state_us':
            us = decode(self.us_output_heads)
            is_us = torch.tensor([loc == 'US' for loc in locations], device=x.device)
            delta = torch.where(is_us[None, None, None, :, None, None], us, delta)
        if config['us_error'] == 'shared_factor':
            if national_z is None:
                national_z = torch.randn(delta.shape[0], n, targets, device=x.device, dtype=delta.dtype)
            if national_z.shape != (delta.shape[0], n, targets):
                raise ValueError('National noise must have shape [members, episodes, channels]')
            delta = delta + national_z[:, :, None, None, :, None] * F.softplus(self.national_scale)[None, None, None, None, :, None]
        delta = delta.squeeze(-1).permute(0, 1, 2, 4, 3)
        target_values = values[:, :, config['target_input_indices']]
        target_mask = mask[:, :, config['target_input_indices']]
        idx = (target_mask * torch.arange(1, p + 1, device=x.device)[None, :, None, None]).argmax(1)
        anchor = target_values.gather(1, idx[:, None]).squeeze(1)
        anchor = torch.where(target_mask.any(1), anchor, anchor.new_full((), .01))
        if config.get('empty_anchor'):
            # Only replace absent histories. A reported zero is a valid level.
            counts = self.admissions
            fallback = self.missing_admission_level(raw, target_mask, idx)
            level = transform_counts(fallback, population, config['count_transform'])
            indices = [config['target_input_indices'][j] for j in counts]
            anchor[:, counts] = torch.where(target_mask[:, :, counts].any(1), anchor[:, counts],
                                             level / input_scale[indices])
        # Per-horizon anchor [N,H,C,L]. Damped growth (2026-10-06): add the latest
        # two-week slope in model space, damped by 1/2 per week ahead (1, 1.5, 1.75, 1.875);
        # only where the newest and two-weeks-earlier context cells are both observed.
        anchor = anchor[:, None].expand(-1, len(config['horizons']), -1, -1)
        if config.get('growth_anchor') and p >= 3:
            target_valid = valid[:, :, config['target_input_indices']]
            ok = target_valid[:, -1] & target_valid[:, -3]
            slope = torch.where(ok, (target_values[:, -1] - target_values[:, -3]) / 2, torch.zeros_like(target_values[:, -1]))
            damping = x.new_tensor([sum(.5 ** i for i in range(max(0, t))) for t in config['horizons']])
            anchor = anchor + slope[:, None] * damping[None, :, None, None]
        result = torch.zeros_like(delta)
        target_scales = input_scale[config['target_input_indices']]
        target_offsets = offset[config['target_input_indices']] if offset is not None else None
        count_targets = [i for i, unit in enumerate(config['target_units']) if unit == 'count']
        proportion_targets = [i for i, unit in enumerate(config['target_units']) if unit == 'proportion']
        if count_targets:
            counts = horizon_residual(anchor[:, :, count_targets], delta[:, :, :, count_targets])
            counts = counts * target_scales[None, None, None, count_targets]
            result[:, :, :, count_targets] = invert_counts(counts, population, config['count_transform'])
        if proportion_targets:
            if config['ed_transform'] == 'fourth_root':
                root = horizon_residual(anchor[:, :, proportion_targets], delta[:, :, :, proportion_targets])
                proportions = (root * target_scales[None, None, None, proportion_targets]).pow(4).clamp(max=1)
            else:
                if config['ed_transform'] == 'logit':
                    logit = (anchor[:, :, proportion_targets] * target_scales[None, None, proportion_targets]
                             + target_offsets[None, None, proportion_targets])
                else:
                    value = (anchor[:, :, proportion_targets] * target_scales[None, None, proportion_targets]).clamp(*ED_BOUNDS)
                    logit = torch.logit(value)
                proportions = torch.sigmoid(logit[None] + delta[:, :, :, proportion_targets])
            result[:, :, :, proportion_targets] = proportions
        return result


def jitter_calendar(calendar, days):
    """Shift each row's date by a uniform offset within +/- days: rotate the annual sine/cosine and move the days-from-Christmas
    column (days / 182) by the same amount."""
    d = (torch.rand(calendar.shape[0], device=calendar.device, dtype=calendar.dtype) * 2 - 1) * days
    a = d * (2 * math.pi / 365.25)
    s, c = calendar[:, 0], calendar[:, 1]
    return torch.stack((s * a.cos() + c * a.sin(), c * a.cos() - s * a.sin(), calendar[:, 2] + d / 182), -1)


def holiday_shift(calendar,horizons,seen,last,weights,relative):
    """Offsets in log counts or log odds, shared by all members and locations."""
    origin = (calendar[:,2]*182).round()[:,None,None,None]
    lead = calendar.new_tensor(horizons)[None,:,None,None]
    def offset(day):
        return ((day>=0)&(day<7))*weights[0,:,None] + ((day>=7)&(day<14))*weights[1,:,None]
    value = offset(origin+7*lead)
    if relative:
        age = seen.shape[1]-1-last
        value = value - offset(origin-7*age[:,None])*seen.any(1)[:,None]
    return value*(lead>0)


def holiday_features(calendar):
    """Holiday-window features from the calendar columns [sin, cos, days from the season's Christmas / 182] of the newest
    reported week (2026-12-08). k = weeks until Christmas. Christmas/New Year: the newest two reported weeks or the four
    target weeks contain them (-2.5 < k < 3.5): indicator and k / 3. Thanksgiving (about 4.3 weeks before Christmas) in the
    same span: (k - 4.3 + 2) / 5. Zero outside both windows, so no annual phase is given outside mid-November to early
    January."""
    k = -calendar[:, 2] * 26
    xmas = ((k > -2.5) & (k < 3.5)).to(calendar.dtype)
    t = k - 4.3
    thanks = ((t > -1.5) & (t < 3.5)).to(calendar.dtype)
    return torch.stack((xmas, xmas * k / 3, thanks * (t + 2) / 5), -1)


def season_context_features(values, valid, channel, locations, near=8):
    """Where the season stands, here and elsewhere (2026-12-07; scripts/season_structure.py).

    From the first target's input history over the lookback (model space, as the network sees it): per location, the
    drop from the window maximum to the newest observed value and the weeks since that maximum (/ lookback); then the
    mean of those two and of 'apparently past the peak' (maximum at least 3 weeks old) over every state and over the
    `near` nearest states (centroid distance). The national row is left out of both averages. [N, L, 8]."""
    v, ok = values[:, :, channel], valid[:, :, channel].bool()  # [N, P, L]
    n, p, l = v.shape
    steps = torch.arange(p, device=v.device)[None, :, None]
    seen = ok.any(1)
    top = torch.where(ok, v, torch.finfo(v.dtype).min).argmax(1)  # [N, L]
    newest = torch.where(ok, steps, -1).amax(1).clamp_min(0)
    drop = torch.where(seen, v.gather(1, top[:, None]).squeeze(1) - v.gather(1, newest[:, None]).squeeze(1), 0)
    since = torch.where(seen, (newest - top).clamp_min(0).to(v.dtype), 0)
    past = (since >= 3).to(v.dtype)
    own = torch.stack((drop, since / p, past), -1)  # [N, L, 3]
    states = seen & v.new_tensor([loc != 'US' for loc in locations], dtype=torch.bool)[None]
    w = states.to(v.dtype)
    national = (own * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)  # [N, 3]
    xy = v.new_tensor([COORDINATES.get(loc, [0., 0.])[:2] for loc in locations])
    d = ((xy[:, None] - xy[None]) ** 2).sum(-1) + torch.eye(l, device=v.device) * 1e9
    d = torch.where(v.new_tensor([loc == 'US' for loc in locations], dtype=torch.bool)[None], 1e9, d)
    nn_idx = d.topk(min(near, l - 1), largest=False).indices  # [L, near]
    wn = w[:, nn_idx]  # [N, L, near]
    regional = (own[:, nn_idx] * wn[..., None]).sum(2) / wn.sum(2, keepdim=True).clamp_min(1)  # [N, L, 3]
    return torch.cat((own[..., :2], national[:, None].expand(-1, l, -1), regional), -1)


def recent_dynamics(values, mask):
    """Causal last two weekly slopes, acceleration and age, with validity flags."""
    n, p, c, l = values.shape
    zero = values.new_zeros(n, c, l)
    valid = mask[:, -1] * mask[:, -2] if p >= 2 else zero
    prior_valid = mask[:, -2] * mask[:, -3] if p >= 3 else zero
    slope = (values[:, -1] - values[:, -2]) * valid if p >= 2 else zero
    prior = (values[:, -2] - values[:, -3]) * prior_valid if p >= 3 else zero
    acceleration_valid = valid * prior_valid
    acceleration = (slope - prior) * acceleration_valid
    last = (mask * torch.arange(1, p + 1, device=values.device)[None, :, None, None]).amax(1)
    age = (p - last) / p
    return torch.stack((slope, acceleration, age, valid, acceleration_valid), 2).reshape(n, c * 5, l)


class IndependentBundle(nn.Module):
    """`fit_partition != 'all'`: separately fitted component models, one per channel group."""
    def __init__(self, models, groups):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.groups = groups
        self.config = models[0].config

    def forward(self, *args, members=8, **kwargs):
        outputs = [model(*args, members=members, **kwargs)[:, :, :, group]
                   for model, group in zip(self.models, self.groups)]
        order = [c for group in self.groups for c in group]
        combined = torch.cat(outputs, 3)
        targets = len(self.config['target_names'])
        result = combined.new_zeros((*combined.shape[:3], targets, combined.shape[-1]))
        result[:,:,:,order] = combined
        return result


def checkpoint(model, metadata):
    import json
    metadata = json.loads(json.dumps(metadata))
    if isinstance(model, IndependentBundle):
        return dict(groups=model.groups, components=[checkpoint(m, {}) for m in model.models], metadata=metadata)
    return dict(config=model.config, state_dict={k: v.cpu() for k, v in model.state_dict().items()}, metadata=metadata)


def load_model(saved):
    if 'components' in saved:
        return IndependentBundle([load_model(c) for c in saved['components']], saved['groups'])
    config = dict(saved['config'])
    # Input flags removed on 2026-10-08 with the routes that set them; every pilot-route
    # checkpoint (B3-B7, System2) has both False and loads unchanged.
    for retired in ('supplied_final', 'supplied_estimated'):
        if config.pop(retired, False):
            raise ValueError(f'Checkpoint uses {retired}, removed on 2026-10-08')
    # Derived again from the other options in __init__; not an argument of Model.
    config.pop('remote_groups', None)
    config.pop('target_remote', None)
    factory = Model
    if config.get('encoder') in ('series_mlp', 'series_mixer'):
        from .series import SeriesModel
        factory = SeriesModel
    model = factory(**config)
    model.load_state_dict(saved['state_dict'])
    return model

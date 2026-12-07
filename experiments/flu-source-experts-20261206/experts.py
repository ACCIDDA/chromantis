"""CPU source-specific admission experts and a regularized proper-score mixture gate."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax
from sklearn.linear_model import Ridge

from chromantis.dataset.cv import season
from chromantis.evaluation.ensembles import W
from chromantis.evaluation.quantiles import LEVELS


EXPERTS = ('Bes', 'ED share', 'ILINet and clinical lab')
HORIZONS = np.arange(4)


def recent_trend(data, mask, length):
    """Least-squares growth per elapsed week, with an explicit missing-history flag."""
    x, valid = data[:, -length:], mask[:, -length:]
    t = np.arange(x.shape[1])[None, :, None, None]
    n = valid.sum(1)
    centered = t - (np.where(valid, t, 0).sum(1) / np.maximum(n, 1))[:, None]
    denominator = np.where(valid, centered ** 2, 0.).sum(1)
    result = np.divide(np.where(valid, x * centered, 0.).sum(1), np.maximum(denominator, 1e-12),
                       where=n > 1, out=np.zeros_like(denominator))
    return result, n > 1


def latest(values, seen):
    position = np.where(seen, np.arange(values.shape[1])[None, :, None, None], -1).max(1)
    chosen = np.take_along_axis(values, position.clip(min=0)[:, None], axis=1)[:, 0]
    return np.where(position >= 0, chosen, np.nan), values.shape[1] - 1 - position


def describe(episodes, source):
    """Use only the permitted source histories and one shared admission level and age."""
    original = np.stack([e['values'] for e in episodes])
    available = np.stack([e['available'] for e in episodes])
    anchor, age = latest(np.log1p(original[:, :, :1]), available[:, :, :1])
    if source == 'ED share':
        own = logit(np.clip(original[:, :, 1:2], 1e-6, 1-1e-6))
        seen = available[:, :, 1:2]
        quality = seen[:, -4:].mean((1, 2))
    elif source == 'ILINet and clinical lab':
        allowed = ('ilinet_ili', 'clinical_lab_flu_pct_positive')
        if any(tuple(e['covariate_names']) != allowed for e in episodes):
            raise ValueError('The sentinel expert must receive only ILINet and clinical lab')
        covariates = np.stack([e['covariates'] for e in episodes])
        own = np.log1p(covariates[..., 0, :].astype(float).clip(min=0))
        seen = covariates[..., 1, :].astype(bool)
        if seen[:, -1].any():
            raise ValueError('Sentinel observations must respect the one-week input lag')
        quality = seen[:, -4:-1].mean((1, 2))
    else:
        raise ValueError(f'Unknown source expert: {source}')
    last, last_age = latest(own, seen)
    short, short_seen = recent_trend(own, seen, 3)
    long, long_seen = recent_trend(own, seen, 6)
    features = np.concatenate([age, np.nan_to_num(last), last_age, short, long, short_seen, long_seen], axis=1)
    return anchor[:, 0], features.transpose(0, 2, 1), seen[:, -4:].any((1, 2)), quality


@dataclass
class AdmissionRidge:
    fallback: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    intercepts: np.ndarray
    national: np.ndarray

    def predict(self, anchor, features):
        admission = np.where(np.isfinite(anchor), anchor, self.fallback)
        x = np.concatenate([admission[..., None], features], axis=-1)
        out = np.repeat(admission[:, None], len(HORIZONS), axis=1)
        for g, locs in enumerate((~self.national, self.national)):
            normalized = (x[:, locs] - self.centers[g]) / self.scales[g]
            delta = np.einsum('nlf,hf->nhl', normalized, self.coefficients[g])
            out[..., locs] += delta + self.intercepts[g][None, :, None]
        return out


def ridge(anchor, features, eligible, y, observed, national):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fallback = np.nanmedian(anchor, axis=0)
    pooled = np.nanmedian(anchor)
    if not np.isfinite(pooled):
        raise ValueError('The common admission anchor has no fitting data')
    fallback = np.where(np.isfinite(fallback), fallback, pooled)
    admission = np.where(np.isfinite(anchor), anchor, fallback)
    x = np.concatenate([admission[..., None], features], axis=-1)
    centers, scales, coefficients, intercepts = [], [], [], []
    for locs in (~national, national):
        available = eligible[:, locs].ravel()
        flat = x[:, locs].reshape(-1, x.shape[-1])
        if not available.any():
            raise ValueError('A source has no eligible training histories in one geography')
        center = flat[available].mean(0)
        sd = flat[available].std(0)
        scale = np.where(sd > 1e-8, sd, 1.)
        z = (flat - center) / scale
        beta, intercept = [], []
        for h in HORIZONS:
            keep = available & observed[:, h, locs].ravel()
            if not keep.any():
                raise ValueError('No observed future admissions in an eligible fitting group')
            delta = (y[:, h] - admission)[:, locs].ravel()
            model = Ridge(alpha=10.).fit(z[keep], delta[keep])
            beta.append(model.coef_)
            intercept.append(model.intercept_)
        centers.append(center)
        scales.append(scale)
        coefficients.append(beta)
        intercepts.append(intercept)
    return AdmissionRidge(fallback, np.asarray(centers), np.asarray(scales),
                          np.asarray(coefficients), np.asarray(intercepts), national)


@dataclass
class SourceExpert:
    source: str
    model: AdmissionRidge
    residual_quantiles: np.ndarray
    audit: dict

    def forecast(self, episodes):
        anchor, x, eligible, quality = describe(episodes, self.source)
        median = self.model.predict(anchor, x)
        q = np.empty((len(LEVELS), *median.shape))
        for g, locs in enumerate((~self.model.national, self.model.national)):
            q[..., locs] = median[None, ..., locs] + self.residual_quantiles[g][:, None, :, None]
        counts = np.floor(np.expm1(np.clip(q, 0., 20.)) + .5)
        return counts, eligible, quality


def fit_source(episodes, source):
    anchor, x, eligible, _ = describe(episodes, source)
    y = np.log1p(np.stack([e['target_values'][:, 0] for e in episodes]))
    observed = np.stack([e['target_available'][:, 0] for e in episodes])
    native_us = np.asarray(episodes[0]['locations']) == 'US'
    seasons = np.array([season(e['context_dates'][-1]) for e in episodes])
    supported = (eligible[:, None] & observed).any((1, 2))
    years = sorted(set(seasons[supported]))
    if len(years) < 2:
        raise ValueError(f'{source} has fewer than two usable archived fitting seasons')
    errors = np.full_like(y, np.nan, dtype=float)
    target_seasons = np.array([[season(day) for day in e['target_dates']] for e in episodes])
    context_seasons = [{season(day) for day in e['context_dates']} for e in episodes]
    within_season = target_seasons == seasons[:, None]
    for held in years:
        other_context = np.array([held not in dates for dates in context_seasons])
        keep = other_context & (target_seasons != held).all(1)
        test = seasons == held
        model = ridge(anchor[keep], x[keep], eligible[keep], y[keep], observed[keep], native_us)
        errors[test] = y[test] - model.predict(anchor[test], x[test])
    residual_quantiles, support = [], []
    for locs in (~native_us, native_us):
        offsets, counts = [], []
        for h in HORIZONS:
            use = (eligible & observed[:, h] & within_season[:, h, None])[:, locs]
            residuals = errors[:, h, locs][use]
            if len(residuals) < 10 or not np.isfinite(residuals).all():
                raise ValueError(f'{source} has incomplete held-season residuals at horizon {h}')
            offsets.append(np.quantile(residuals, LEVELS))
            counts.append(len(residuals))
        residual_quantiles.append(np.stack(offsets, axis=1))
        support.append(counts)
    model = ridge(anchor, x, eligible, y, observed, native_us)
    return SourceExpert(source, model, np.asarray(residual_quantiles),
                        dict(seasons=years, residual_tasks=support, training_episodes=int(supported.sum())))


def native_draws(q):
    """Common deterministic quadrature over each expert's count quantile function."""
    return np.einsum('...kq,mq->...km', q, W)


def crps_terms(draws, observed):
    """Return E|Xi−y| and E|Xi−Xj| including independent draws within each expert."""
    n, experts, members = draws.shape
    means = np.abs(draws - observed[:, None, None]).mean(-1)
    pair = np.empty((n, experts, experts))
    for j in range(experts):
        for k in range(j, experts):
            for u, (a, b) in enumerate(zip(draws[:, j], draws[:, k])):
                t = np.searchsorted(b, a, side='right')
                cumulative = np.r_[0., b.cumsum()]
                distance = (a * (2*t-members) + cumulative[-1] - 2*cumulative[t]).mean() / members
                pair[u, j, k] = pair[u, k, j] = distance
    return means, pair


def gate_features(horizon, quality, adaptive):
    trivial = np.ones((*quality.shape, 1))
    if not adaptive:
        return trivial
    centered_horizon = np.broadcast_to((horizon[:, None] - 1.5) / 1.5, quality.shape)
    return np.concatenate([trivial, centered_horizon[..., None], (2*quality-1)[..., None]], axis=-1)


def mixture_weights(coefficients, horizon, quality, eligible):
    design = gate_features(horizon, quality, coefficients.shape[1] == 3)
    expert_logits = np.einsum('tif,if->ti', design, coefficients)
    logits = np.column_stack([np.zeros(len(design)), expert_logits])
    if not eligible[:, 0].all():
        raise ValueError('Bes must always be eligible')
    return softmax(np.where(eligible, logits, -np.inf), axis=1)


def fit_gate(quantiles, y, horizon, quality, eligible, issue):
    draws = np.log1p(native_draws(quantiles))
    absolute, pair = crps_terms(draws, np.log1p(y))
    _, week, count = np.unique(issue, return_inverse=True, return_counts=True)
    importance = 1. / (len(count) * count[week])
    equal = eligible / eligible.sum(1, keepdims=True)

    def risk(weight):
        paired = np.einsum('tij,tj->ti', pair, weight)
        return np.dot(importance, (weight * (absolute - .5 * paired)).sum(1)), absolute - paired

    base, _ = risk(equal)
    strength = .10 * base
    fitted = {}
    for arm, adaptive in [('learned_static', False), ('adaptive', True)]:
        design = gate_features(horizon, quality, adaptive)
        n_features = design.shape[-1]

        def objective(flat):
            w = mixture_weights(flat.reshape(2, n_features), horizon, quality, eligible)
            crps, gradient_w = risk(w)
            gradient_logits = w * (gradient_w - (w * gradient_w).sum(1, keepdims=True))
            gradient = np.einsum('t,ti,tif->if', importance, gradient_logits[:,1:], design).ravel()
            return crps + strength * np.dot(flat, flat), gradient + 2*strength*flat

        result = minimize(objective, np.zeros(2*n_features), jac=True, method='L-BFGS-B',
                          options=dict(ftol=1e-13, gtol=1e-8, maxiter=150))
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f'{arm} gate failed to converge: {result.message}')
        coef = result.x.reshape(2,n_features)
        unpenalized, _ = risk(mixture_weights(coef, horizon, quality, eligible))
        fitted[arm] = dict(coefficients=coef.tolist(), historical_crps=float(unpenalized))
    return dict(weeks=len(count), tasks=len(y), equal_crps=float(base), penalty_coefficient=float(strength),
                gates=fitted)


def weighted_quantiles(q, weight):
    """Invert a weighted discrete CDF; preserve sole eligible experts' original quantiles."""
    active = (weight > 0).sum(1)
    result = np.empty((len(q), len(LEVELS)))
    single = active == 1
    result[single] = q[single, weight[single].argmax(1)]
    if (~single).any():
        draw = native_draws(q[~single])
        n, experts, members = draw.shape
        w = np.repeat(weight[~single] / members, members, axis=1)
        draw = draw.reshape(n, experts*members)
        order = np.argsort(draw, axis=1, kind='stable')
        values = np.take_along_axis(draw, order, axis=1)
        cdf = np.take_along_axis(w, order, axis=1).cumsum(1)
        pos = (cdf[:, None] < LEVELS[None, :, None]).sum(-1).clip(max=values.shape[1]-1)
        result[~single] = np.floor(np.take_along_axis(values, pos, axis=1) + .5)
    return result

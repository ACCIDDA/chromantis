"""Past-only reporting corrections and a statistical four-week FluSight growth expert."""

from dataclasses import dataclass
from datetime import timedelta
import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from chromantis.dataset.build import context_end
from chromantis.dataset.cv import season
from chromantis.evaluation.quantiles import LEVELS


CHANNELS = ('nhsn_flu_admissions', 'nssp_flu_proportion')
MAX_REVISION = np.log(4.)
MATURE_AGE = 12


def coverage_deficit(coverage, newest):
    """Changes in hospital reporting relative to the same issuance's ages 4–8."""
    values = coverage[-9:-4]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        usual = np.nanmedian(np.where(values > 0, values, np.nan), axis=0)
    seen = coverage[newest]
    valid = (seen > 0) & np.isfinite(usual) & ((values > 0).sum(0) >= 3)
    return np.where(valid, np.log(usual / np.where(valid, seen, 1)), np.nan)


def archived_revision_pairs(panel, permitted, cutoff):
    """Compare each seen age 0/1 report with the real age-12 report for the same event week."""
    names = list(panel['target_names'])
    channels = [names.index(name) for name in CHANNELS]
    cov_idx = list(panel['covariate_names']).index('hosprep_flu')
    dates = {str(day): i for i, day in enumerate(panel['dates'])}
    issues = {dates[context_end(issuance)]: w for w, issuance in enumerate(panel['issuance_dates'])
              if context_end(issuance) in dates and str(issuance) < str(cutoff)}
    records = []
    for origin, w in issues.items():
        if origin < 8:
            continue
        coverage = panel['asof_covariates'][w, origin - 8:origin + 1, :, cov_idx]
        for age in (0, 1):
            t = origin - age
            day = str(panel['dates'][t])
            mature = issues.get(t + MATURE_AGE)
            if season(day) not in permitted or mature is None:
                continue
            raw = panel['asof_targets'][w, t][:, channels].T
            later = panel['asof_targets'][mature, t][:, channels].T
            deficit = coverage_deficit(coverage, -age - 1)
            records.append(dict(age=age, day=day, issue=str(panel['issuance_dates'][w]),
                                mature_issue=str(panel['issuance_dates'][mature]), raw=raw, later=later,
                                coverage_deficit=deficit))
    return records


@dataclass
class ReportingCorrection:
    base: np.ndarray  # [age, target, location]
    coverage_intercept: np.ndarray
    coverage_slope: np.ndarray
    coverage_location: np.ndarray
    audit: list

    def apply(self, episodes):
        out = []
        for e in episodes:
            values = e['values'].copy()
            cov = e['covariates'][:, e['covariate_names'].index('hosprep_flu')]
            coverage = np.where(cov[:, 1].astype(bool), cov[:, 0], np.nan)
            for age in (0, 1):
                rel = self.base[age].copy()
                deficit = coverage_deficit(coverage, -age - 1)
                valid = np.isfinite(deficit) & np.isfinite(self.coverage_intercept[age])
                adjusted = self.coverage_intercept[age] + self.coverage_slope[age] * deficit
                rel[0] = np.where(valid, adjusted + self.coverage_location[age], rel[0])
                values[-age - 1] = corrected_value(values[-age - 1], rel, e['available'][-age - 1])
            out.append(dict(e, values=values))
        return out


def corrected_value(raw, change, observed):
    floor = np.array([1., .0001])[:, None]
    result = np.maximum(0, (raw + floor) * np.exp(np.clip(change, -MAX_REVISION, MAX_REVISION)) - floor)
    result[1] = np.minimum(1., result[1])
    return np.where(observed, result, 0.).astype(np.float32)


def location_adjustment(values, observed, pooled):
    """Twenty pooled pseudo-pairs keep sparse locations close to the age-wide estimate."""
    counts = observed.sum(0)
    return np.where(observed, values - pooled, 0.).sum(0) / (counts + 20)


def fit_reporting_correction(records, locations):
    states = np.asarray(locations) != 'US'
    n_locations = len(states)
    base = np.zeros((2, 2, n_locations))
    intercept = np.full(2, np.nan)
    slope = np.zeros(2)
    offsets = np.zeros((2, n_locations))
    audit = []
    for age in (0, 1):
        rows = [r for r in records if r['age'] == age]
        if not rows:
            continue
        raw = np.stack([r['raw'] for r in rows])
        later = np.stack([r['later'] for r in rows])
        seen = np.isfinite(raw) & np.isfinite(later)
        floor = np.array([1., .0001])[None, :, None]
        changes = np.clip(np.log((later + floor) / (raw + floor)), -MAX_REVISION, MAX_REVISION)
        audit.append(dict(age=age, pairs=seen.sum((0, 2)).tolist(), coverage_pairs=0, coverage_weeks=0,
                          first_issue=rows[0]['issue'], last_mature_issue=rows[-1]['mature_issue']))
        for k in range(2):
            supported = seen[:, k, states]
            if supported.any():
                pooled = changes[:, k, states][supported].mean()
                base[age, k] = pooled + location_adjustment(changes[:, k], seen[:, k], pooled)
        deficit = np.stack([r['coverage_deficit'] for r in rows])
        valid = np.isfinite(deficit) & seen[:, 0]
        eligible = valid[:, states]
        weeks = int(eligible.any(1).sum())
        audit[-1].update(coverage_pairs=int(eligible.sum()), coverage_weeks=weeks)
        if weeks < 8:
            continue
        x, y = deficit[:, states][eligible], changes[:, 0, states][eligible]
        # One shared slope on the log coverage deficit. State and US intercepts shrink toward the pool.
        centered_x, centered_y = x - x.mean(), y - y.mean()
        slope[age] = np.clip(np.dot(centered_x, centered_y) / (np.dot(centered_x, centered_x) + 1.), 0., 2.)
        intercept[age] = y.mean() - slope[age] * x.mean()
        remaining = changes[:, 0] - slope[age] * deficit
        offsets[age] = location_adjustment(remaining, valid, intercept[age])
    return ReportingCorrection(base, intercept, slope, offsets, audit)


def transformed(x):
    out = x.astype(float).copy()
    out[..., 0, :] = np.log1p(out[..., 0, :])
    out[..., 1, :] = logit(np.clip(out[..., 1, :], 1e-6, 1 - 1e-6))
    return out


def inverse(x):
    values = x.copy()
    values[..., 0, :] = np.floor(np.expm1(np.clip(x[..., 0, :], 0., 20.)) + .5)
    values[..., 1, :] = np.minimum(.25, expit(x[..., 1, :]))
    return values


def trend(x, mask, length):
    """Slope per elapsed week over available recent values; zeros with a separate support flag."""
    x = x[:, -length:]
    mask = mask[:, -length:]
    t = np.arange(x.shape[1])[None, :, None, None]
    n = mask.sum(1)
    centered = t - (np.where(mask, t, 0.).sum(1) / np.maximum(n, 1))[:, None]
    denominator = np.where(mask, centered ** 2, 0.).sum(1)
    slope = np.divide(np.where(mask, x * centered, 0.).sum(1),
                      np.maximum(denominator, 1e-12), out=np.zeros_like(denominator), where=n > 1)
    return slope, n > 1


def histories(episodes):
    mask = np.stack([e['available'] for e in episodes])
    x = transformed(np.stack([e['values'] for e in episodes]))
    latest = np.where(mask, np.arange(x.shape[1])[None, :, None, None], -1).max(1)
    level = np.take_along_axis(x, np.maximum(latest, 0)[:, None], axis=1)[:, 0]
    level = np.where(latest >= 0, level, np.nan)
    age = x.shape[1] - 1 - latest
    short, short_seen = trend(x, mask, 3)
    long, long_seen = trend(x, mask, 6)
    return level, np.concatenate([age, short, long, short_seen, long_seen], axis=1)


@dataclass
class PointModel:
    fallback: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercepts: np.ndarray
    national: np.ndarray

    def predict(self, level, features):
        anchor = np.where(np.isfinite(level), level, self.fallback)
        x = np.concatenate([anchor, features], axis=1).transpose(0, 2, 1)
        result = np.repeat(anchor[:, None], self.intercepts.shape[1], axis=1)
        for g, locs in enumerate((~self.national, self.national)):
            data = (x[:, locs] - self.center[g]) / self.scale[g]
            result[..., locs] += np.einsum('nlf,hcf->nhcl', data, self.coefficients[g]) + self.intercepts[g][None, ..., None]
        return result


def fit_point(level, features, y, observed, national):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fallback = np.nanmedian(level, axis=0)
    pooled = np.nanmedian(level, axis=(0, 2))
    if not np.isfinite(pooled).all():
        raise ValueError('Each surveillance target needs a supported training history')
    fallback = np.where(np.isfinite(fallback), fallback, pooled[:, None])
    anchor = np.where(np.isfinite(level), level, fallback)
    x = np.concatenate([anchor, features], axis=1).transpose(0, 2, 1)
    changes = y - anchor[:, None]
    center, scale, coefficients, intercepts = [], [], [], []
    for locs in (~national, national):
        values = x[:, locs].reshape(-1, x.shape[-1])
        mu, sd = values.mean(0), values.std(0)
        sd = np.where(sd > 1e-8, sd, 1.)
        values = (values - mu) / sd
        coef = np.zeros((y.shape[1], y.shape[2], x.shape[-1]))
        linear = np.zeros(coef.shape[:2])
        for h, k in np.ndindex(linear.shape):
            target = changes[:, h, k, locs].ravel()
            valid = observed[:, h, k, locs].ravel()
            if not valid.any():
                raise ValueError('No future training labels for a target and geographic model')
            model = Ridge(alpha=10.).fit(values[valid], target[valid])
            coef[h, k], linear[h, k] = model.coef_, model.intercept_
        center.append(mu)
        scale.append(sd)
        coefficients.append(coef)
        intercepts.append(linear)
    return PointModel(fallback, np.stack(center), np.stack(scale), np.stack(coefficients), np.stack(intercepts), national)


@dataclass
class GrowthForecast:
    point: PointModel
    residual_paths: tuple

    def quantiles(self, episodes):
        central = self.point.predict(*histories(episodes))
        result = np.empty((len(LEVELS), *central.shape))
        for residuals, locs in zip(self.residual_paths, (~self.point.national, self.point.national)):
            marginal = np.quantile(residuals, LEVELS, axis=0)
            result[..., locs] = central[None, ..., locs] + marginal[:, None, :, :, None]
        return inverse(result)


def fit_growth(episodes):
    level, features = histories(episodes)
    y = transformed(np.stack([e['target_values'] for e in episodes]))
    valid = np.stack([e['target_available'] for e in episodes])
    labels = np.array([season(e['context_dates'][-1]) for e in episodes])
    national = np.asarray(episodes[0]['locations']) == 'US'
    residuals = np.empty_like(y)
    for held in sorted(set(labels)):
        kept = labels != held
        model = fit_point(level[kept], features[kept], y[kept], valid[kept], national)
        residuals[~kept] = y[~kept] - model.predict(level[~kept], features[~kept])
    paths = []
    for locs in (~national, national):
        complete = valid[..., locs].all((1, 2))
        paths.append(residuals[..., locs].transpose(0, 3, 1, 2)[complete])
        if len(paths[-1]) < 25:
            raise ValueError('Insufficient complete held-season residual paths')
    return GrowthForecast(fit_point(level, features, y, valid, national), tuple(paths))

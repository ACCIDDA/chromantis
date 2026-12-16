"""Native-unit loss normalization and explicit season/target/location weights.

Unchanged fair-CRPS loss weighting (docs/architecture.md:
"No change to the fair-CRPS loss ... only where that logic lives").
"""
import numpy as np

from chromantis.dataset.cv import season

# Training-loss weights. They equalled the B0 ranking score's weights (admissions 1,
# ED .5; states/DC 80%, US 20%); that composite score was retired on 2026-10-08
# (`evaluation/ranking.py`), the loss weights did not change. Channel weights are the
# scenario option `loss_weights`; the US share is fixed.
US_WEIGHT = .2
SCALE_MIN_WEEKS = 26
LOSS_DEFINITION = ('Native-unit fair CRPS / training channel-location Q95; equal seasons by target date; '
                   'within season normalize available channel weights; states/DC 80% equally, US 20%. '
                   'Q95 pools toward channel Q95 below 26 observed weeks; floors 1 admission/.001 ED. '
                   'Absent geography groups are renormalized over available groups. '
                   'Training normalization is a surrogate, not ensemble-relative WIS.')

def loss_scales(panel, units):
    """[C,L] native Q95 from unique permitted weeks [T,C,value_or_mask,L].

    Below 26 observed weeks use alpha*local + (1-alpha)*pooled, alpha=n/26.
    A floor protects constant-zero series. Input transforms are irrelevant here.
    """
    if len(units) != panel.shape[1]:
        raise ValueError('One unit is required per target channel')
    scales = np.empty((len(units), panel.shape[-1]), dtype=float)
    for c, unit in enumerate(units):
        floor = 1. if unit == 'count' else .001
        values, valid = panel[:, c, 0], panel[:, c, 1].astype(bool)
        pooled = float(np.quantile(values[valid], .95)) if valid.any() else floor
        for l in range(panel.shape[-1]):
            observed = values[:, l][valid[:, l]]
            local = float(np.quantile(observed, .95)) if observed.size else pooled
            alpha = min(observed.size / SCALE_MIN_WEEKS, 1.)
            scales[c, l] = max(alpha * local + (1 - alpha) * pooled, floor)
    return scales.tolist()


def loss_cell_weights(episodes, channel_weights):
    """Fixed [N,H,C,L] coefficients summing to one over the whole partition.

    Group by target-date season, then eligible channels, then geography and
    location. Average valid dates/horizons within each location.
    """
    mask = np.stack([e['Y'][:, :, 1, :].astype(bool) for e in episodes])
    dates = np.array([[season(day) for day in e['target_dates']] for e in episodes])
    locations = np.asarray(episodes[0]['locations'])
    channel_weights = np.asarray(channel_weights, dtype=float)
    if channel_weights.shape != (mask.shape[2],) or np.any(channel_weights < 0) or not np.isfinite(channel_weights).all():
        raise ValueError(f'Need {mask.shape[2]} finite nonnegative target weights')
    result = np.zeros(mask.shape, dtype=np.float32)
    seasons_used = 0
    for label in np.unique(dates):
        selected = mask & (dates == label)[:, :, None, None]
        counts = selected.sum(axis=(0, 1))
        available = counts.any(axis=1)
        weights = channel_weights * available
        if not weights.sum():
            continue
        weights = weights / weights.sum()
        seasons_used += 1
        for c, weight in enumerate(weights):
            if not weight:
                continue
            states = (locations != 'US') & (counts[c] > 0)
            national = (locations == 'US') & (counts[c] > 0)
            groups = [(states, 1 - US_WEIGHT), (national, US_WEIGHT)]
            group_total = sum(w for locs, w in groups if locs.any())
            for locs, group_weight in groups:
                if locs.any():
                    per_location = np.zeros(len(locations))
                    per_location[locs] = weight * group_weight / group_total / locs.sum() / counts[c, locs]
                    result[:, :, c] += selected[:, :, c] * per_location
    if not seasons_used:
        raise ValueError('No supervised cells with positive objective weight')
    return result / seasons_used


def training_mix(weights, episodes, horizons, seed, season_bag, far_share):
    """Reweight only optimization. Preserve each target/location's total in each objective."""
    h = np.asarray(horizons)
    if sorted(h[h > 0]) != [1, 2, 3, 4]:
        raise ValueError('training_mix requires four forecast weeks')
    dates = np.array([[season(day) for day in e['target_dates']] for e in episodes])
    out = weights.copy()
    for future in (False, True):
        active = (h > 0) == future
        if not active.any():
            continue
        draws = np.ones(dates.shape)
        for label in np.unique(dates[:, active]):
            cells = (dates == label) & active[None, :]
            if far_share and future:
                far = cells & (h > 2)
                near = cells & (h <= 2)
                a, b = [weights[ix].sum(axis=0, dtype=np.float64) for ix in (near, far)]
                for ix, mass, share in [(near, a, 1 - far_share), (far, b, far_share)]:
                    out[ix] *= np.divide((a + b) * share, mass, out=np.ones_like(mass), where=(a > 0) & (b > 0))
            if season_bag:
                # Same draw for all states, horizons and targets, including the refit.
                draws[cells] = np.random.default_rng([seed, int(label[:4]), 1612]).exponential()
        if season_bag:
            original = out[:, active].sum(axis=(0, 1), dtype=np.float64)
            drawn = out[:, active] * draws[:, active, None, None]
            mass = drawn.sum(axis=(0, 1))
            scale = np.divide(original, mass, out=np.ones_like(mass), where=mass > 0)
            out[:, active] = (1 - season_bag) * out[:, active] + season_bag * drawn * scale
    return out

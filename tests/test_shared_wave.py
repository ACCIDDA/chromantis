"""Scientific checks: lag direction, observation dates, units and latent invariance."""
import torch
from chromantis.model.shared_wave import observe_wave


def test_stale_anchors_advance_from_their_own_week_and_latent_scale_cancels():
    p, horizons = 4, [1, 2, 3, 4]
    activity = (.2 * torch.arange(-p-1, 5.)).reshape(1, 1, -1, 1)
    history = torch.tensor([100., .02]).reshape(1, 1, 2, 1).expand(1, p, 2, 1).clone()
    mask = torch.ones_like(history, dtype=torch.bool)
    mask[:, -1, 0] = False
    weights = torch.tensor([[[.2, .5, .3]]])
    drift = torch.zeros(1, 1)
    out = observe_wave(activity, weights, drift, history, mask, horizons, ['count', 'proportion'])
    expected_count = 100.5 * torch.exp(.2 * torch.arange(2., 6.)) - .5
    expected_ed = torch.sigmoid(torch.logit(torch.tensor(.02)) + .2 * torch.arange(1., 5.))
    torch.testing.assert_close(out[0, 0, :, 0, 0], expected_count)
    torch.testing.assert_close(out[0, 0, :, 1, 0], expected_ed)
    shifted = observe_wave(activity + 20, weights, drift, history, mask, horizons, ['count', 'proportion'])
    torch.testing.assert_close(out, shifted, rtol=3e-6, atol=1e-6)


def test_causal_lag_shifts_the_crest_later_and_flat_activity_preserves_levels():
    p, horizons = 4, [1, 2, 3, 4]
    time = torch.arange(-p-1, 5.)
    activity = (-.2 * (time-1).square()).reshape(1, 1, -1, 1)
    history = torch.tensor([100., .02]).reshape(1, 1, 2, 1).expand(1, p, 2, 1).clone()
    mask = torch.ones_like(history, dtype=torch.bool)
    weights, drift = torch.tensor([[[0., 1., 0.]]]), torch.zeros(1, 1)
    out = observe_wave(activity, weights, drift, history, mask, horizons, ['count', 'proportion'])
    assert out[0, 0, :, 1, 0].argmax() == 0  # ED crest at week 1
    assert out[0, 0, :, 0, 0].argmax() == 1  # admission crest at week 2
    flat = observe_wave(torch.zeros_like(activity), weights, drift, history, mask, horizons, ['count', 'proportion'])
    torch.testing.assert_close(flat[0], history)


def test_archive_only_inputs_never_depend_on_finalized_history_or_covariates(panel, problem):
    import numpy as np
    from chromantis.dataset.episodes import episodes
    changed = dict(panel)
    for name in ('targets', 'covariates', 'covariates_national'):
        changed[name] = panel[name] * 7
    args = (problem, problem.input_names('all'), 12, 'archived', ('kinsa_ili',))
    before, after = episodes(panel, *args), episodes(changed, *args)
    assert before and len(before) == len(after)
    for a, b in zip(before, after):
        for key in ('values', 'available', 'covariates', 'filled', 'known_final'):
            np.testing.assert_array_equal(a[key], b[key])
        assert not a['filled'].any() and not a['known_final'].any()
        np.testing.assert_allclose(b['target_values'], 7*a['target_values'])

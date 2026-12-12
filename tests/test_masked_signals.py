import math

import pytest
import torch

from chromantis.experiment.training import masked_signal_loss, sample_hidden_signals
from chromantis.model.network import Model, checkpoint, load_model, weekly_state_summary


def test_weekly_summary_excludes_us_and_requires_matched_observations_for_growth():
    x = torch.tensor([[1., 5., 900.], [3., 999., 700.], [2., 6., 1200.]])[None, :, None, :]
    mask = x != 999.
    result = weekly_state_summary(x, mask, ['AK', 'DC', 'US'])[0]
    expected = torch.tensor([[3., 3., 4.], [2., 0., 2.], [0., 2., -1.],
                             [0., 1., 0.], [1., .5, 1.], [0., .5, .5]])
    torch.testing.assert_close(result, expected)


def test_older_history_only_reaches_the_pooled_season_code():
    torch.manual_seed(231)
    full = Model(lookback=6, width=16, annual_calendar=False, dynamics=True, season_code=4,
                 input_names=['admissions'], input_units=['count'], input_groups=['flu'],
                 target_names=['admissions'], target_units=['count'], target_groups=['flu'],
                 target_input_indices=[0]).eval()
    saved = checkpoint(full, {})
    saved['config'] = dict(saved['config'], local_weeks=3, long_season=True)
    split = load_model(saved).eval()
    saved['config']['long_season'] = False
    recent = load_model(saved).eval()
    x = torch.rand(2, 6, 1, 3)
    visible = torch.ones_like(x, dtype=torch.bool)
    visible[0, -3:, :, 0] = False
    z = torch.randn(4, 2, 16)

    def predict(model, values, hide=None):
        return model(values=values, available=visible, z=z, locations=['NC', 'AK', 'US'], hide=hide)

    early = torch.zeros_like(visible)
    early[:, :3] = True
    torch.testing.assert_close(predict(recent, x), predict(full, x, early))
    torch.testing.assert_close(predict(recent, x), predict(split, x, early))
    changed = x.clone()
    changed[:, :3, :, -1] += 99
    torch.testing.assert_close(predict(split, x), predict(split, changed))
    changed[:, :3, :, 0] += 99
    torch.testing.assert_close(predict(recent, x), predict(recent, changed))
    assert not torch.allclose(predict(split, x), predict(split, changed))
    # Once the message is removed, earlier observations must have no route into local forecasts.
    with torch.no_grad():
        split.season_message.weight.zero_()
    torch.testing.assert_close(predict(split, x), predict(split, changed))


def build_model(covariate_encoder, **options):
    return Model(lookback=3, width=16, dynamics=True, annual_calendar=False, spatial='pooled',
                 signal_features='multiscale', covariate_encoder=covariate_encoder,
                 input_names=['admissions', 'ed'], input_units=['count', 'proportion'], input_groups=['flu', 'flu'],
                 target_names=['admissions', 'ed'], target_units=['count', 'proportion'], target_groups=['flu', 'flu'],
                 target_input_indices=[0, 1], input_scale=[10, 2], covariate_names=['lab'],
                 covariate_offset=[10], covariate_scale=[2], covariate_trained=[[True, False]], **options)


@pytest.mark.parametrize('covariate_encoder', ['summary', 'growth', 'raw'])
def test_hidden_signal_cannot_enter_the_shared_context(covariate_encoder):
    torch.manual_seed(42)
    model = build_model(covariate_encoder, predict_masked_signals=True)
    values = torch.tensor([20., .2]).view(1, 1, 2, 1).expand(2, 3, 2, 2).clone()
    available = torch.ones_like(values, dtype=torch.bool)
    available[0, 2, 0, 1] = False
    covariates = torch.tensor([12., 1]).view(1, 1, 1, 2, 1).expand(2, 3, 1, 2, 2).clone()
    hidden = torch.tensor([[True, False, False], [False, False, True]])

    def predict(values, available, covariates):
        return model.masked_signal_prediction(values, available, None, ['01', 'US'], covariates, hidden)

    prediction, truth, scored = predict(values, available, covariates)
    assert truth[0, 0, 0, 0] == 2
    torch.testing.assert_close(truth[1, 0, 2, 0], torch.tensor(1. if covariate_encoder == 'raw' else math.log(2)))
    assert not scored[0, 2, 0, 1]
    assert not scored[1, :, 2, 1].any()
    assert not scored[0, :, 1:].any()
    assert not scored[1, :, :2].any()

    changed_values, changed_available, changed_covariates = values.clone(), available.clone(), covariates.clone()
    changed_values[0, :, 0] *= 10
    changed_available[0, 0, 0] = False
    changed_covariates[1, :, 0, 0] += 100
    changed_covariates[1, 0, 0, 1] = 0
    changed, changed_truth, _ = predict(changed_values, changed_available, changed_covariates)
    torch.testing.assert_close(changed, prediction)
    assert changed_truth[0, 1, 0, 0] > truth[0, 1, 0, 0]
    assert changed_truth[1, 1, 2, 0] > truth[1, 1, 2, 0]

    masked_signal_loss(prediction, truth, scored).backward()
    for layer in [model.context[0], model.masked_signal_head]:
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    assert model.focal[0].weight.grad is None


def test_masked_loss_balances_signals_and_ignores_unobserved_cells():
    prediction = torch.tensor([[[[1., 1., 1.], [2., float('nan'), 1000.]]]], requires_grad=True)
    observed = torch.tensor([[[[True, True, True], [True, False, False]]]])
    truth = torch.zeros_like(prediction)
    loss = masked_signal_loss(prediction, truth, observed)
    torch.testing.assert_close(loss, torch.tensor(1.))  # average Huber losses 0.5 and 1.5
    loss.backward()
    assert torch.isfinite(prediction.grad).all() and (prediction.grad[~observed] == 0).all()
    assert masked_signal_loss(prediction, truth, torch.zeros_like(observed)) == 0


def test_signal_sampling_leaves_an_observed_predictor():
    available = torch.tensor([[[[True], [False]]], [[[True], [True]]], [[[False], [False]]]])
    covariates = torch.ones(3, 1, 1, 2, 1)
    hidden = sample_hidden_signals(available, covariates, torch.tensor([[False]]), torch.Generator().manual_seed(42))
    assert not hidden[:, 2].any()
    assert hidden.sum(1).tolist() == [0, 1, 0]


def test_auxiliary_head_preserves_initial_forecast_and_checkpoint():
    torch.manual_seed(42)
    control = build_model('summary')
    state = torch.get_rng_state()
    torch.manual_seed(42)
    model = build_model('summary', predict_masked_signals=True)
    assert torch.equal(state, torch.get_rng_state())
    model = load_model(checkpoint(model, {}))
    history = torch.ones(1, 3, 2, 2)
    covariates = torch.ones(1, 3, 1, 2, 2)
    inputs = dict(values=history, available=history.bool(), covariates=covariates, locations=['01', 'US'],
                  z=torch.zeros(2, 1, 16))
    torch.testing.assert_close(control(**inputs), model(**inputs))

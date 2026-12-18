"""Small guards for scientific errors introduced by the exploratory pilot."""
import numpy as np
import pytest
import torch
from chromantis.model.series import SeriesModel, quantile_loss
from chromantis.experiment.training import mixture_quantiles


def test_ordered_quantile_loss_matches_interval_wis():
    from chromantis.evaluation.standard import quantile_scores
    q=np.linspace(0,20,23)
    y=np.array([7.])
    calculated=quantile_loss(torch.tensor(q[:,None]),torch.tensor(y),torch.ones(1)).item()
    expected=quantile_scores(q[None],y).wis.iloc[0]
    assert np.isclose(calculated,expected)


def test_series_head_units_order_and_masked_inputs():
    torch.manual_seed(42)
    names=('fa','ca','ra','fe','ce','re');units=('count',)*3+('proportion',)*3
    groups=('flu','covid','rsv')*2
    m=SeriesModel(lookback=8,width=16,input_names=names,input_units=units,input_groups=groups,
                  target_names=names,target_units=units,target_groups=groups,target_input_indices=range(6))
    x=torch.rand(2,8,6,3);mask=torch.rand(x.shape)>.2;cal=torch.zeros(2,3)
    a=m(x,mask,cal)
    b=m(torch.where(mask,x,x+10000),mask,cal)
    assert torch.equal(a,b)
    assert bool((a[1:]>=a[:-1]).all())
    assert bool((a>=0).all()) and bool((a[:,:,:,3:]<=1).all())


def test_mixture_is_distribution_mixture_not_quantile_average():
    a=np.zeros((23,1));b=np.full((23,1),10.)
    q=mixture_quantiles(a,b)
    assert q[2,0]==0 and q[-3,0]==10
    assert not np.all(q==5)


@pytest.mark.parametrize('decoder', ['quantile', 'growth'])
def test_empty_admission_anchor_uses_visible_same_disease_ed_in_native_units(decoder):
    from chromantis.model.network import Model
    # Reverse ED order so the channel mapping has to follow disease names.
    names = ['fa', 'ca', 'ce', 'fe']
    units = ['count', 'count', 'proportion', 'proportion']
    groups = ['flu', 'covid', 'covid', 'flu']
    model = Model(lookback=4, width=8, decoder=decoder, empty_anchor='ed',
                  count_transform='fourth_root', ed_transform='logit', populations={'NC': 1e7},
                  input_scale=[[2], [3], [4], [5]], scale=[[100], [400], [.04], [.08]],
                  input_names=names, input_units=units, input_groups=groups, target_names=names,
                  target_units=units, target_groups=groups, target_input_indices=range(4))
    for param in model.parameters():
        param.data.zero_()  # median residual is zero
    x = torch.tensor([999., 999., .01, .04]).view(1, 1, 4, 1).repeat(3, 4, 1, 1)
    hide = torch.zeros_like(x, dtype=torch.bool)
    hide[:, :, :2] = True
    hide[:, -1, 2:] = True
    x[:, -1, 2:] = .99
    hide[1, :, 2:] = True
    hide[2, -2, :2] = False
    x[2, -2, :, 0] = torch.tensor([0., 7., .02, .02])
    q = model(values=x, available=torch.ones_like(hide), hide=hide,
              calendar=torch.zeros(3, 3), locations=['NC'])
    torch.testing.assert_close(q[11 if decoder=='quantile' else 0, :, 0, :2, 0],
                               torch.tensor([[50., 100.], [20., 80.], [0., 7.]]))


def test_log_path_bases_keep_reconstruction_and_first_forecast_aligned():
    from chromantis.model.network import GrowthHead
    # Same reconstruction offsets, then common shift 1 and lead-specific terms 2, -1, 0.
    for basis, future in [('levels', [3., 0., 1.]), ('increments', [3., 3., 4.]),
                          ('acceleration', [3., 5., 7.])]:
        head = GrowthHead(8, 4, False, [-1, 0, 1, 2, 3], path_basis=basis)
        with torch.no_grad():
            head.decoder.output.weight.zero_()
            head.decoder.output.bias.copy_(torch.tensor([-.5, .25, 1., 2., -1., 0.]))
        path = head(torch.zeros(1, 1, 1, 1, 8), torch.zeros(1, 1, 4), None, torch.ones(1, 1, 1))
        torch.testing.assert_close(path.flatten(), torch.tensor([.5, 1.25] + [1.25 + x for x in future]))

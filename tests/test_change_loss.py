import torch

from chromantis.experiment.training import change_loss, movement_loss


def test_changes_score_signed_pairs_within_draw_and_skip_missing_labels():
    # Both channels have the same changes after converting ED to tenths of a percent.
    units = torch.tensor([1., .001])[:,None]
    truth = torch.tensor([0., 1., float('nan'), 7.])[None,:,None,None] * units
    paths = torch.tensor([[0., 3., 20., 7.], [1., 0., 12., 1.], [7., 1., 4., 0.]])
    draws = (paths[:,None,:,None,None] * units).requires_grad_()
    weights = torch.tensor([1., 2., 0., 3.])[None,:,None,None].expand_as(truth)
    value = change_loss(draws,truth,truth.isfinite(),weights,('count','proportion'))
    expected = 0.
    for a,b in [(0,1),(0,3),(1,3)]:
        x = torch.log1p(paths[:,b])-torch.log1p(paths[:,a])
        y = torch.log1p(truth[0,b,0,0])-torch.log1p(truth[0,a,0,0])
        score = (x-y).abs().mean() - (x[:,None]-x[None]).abs().sum()/12
        expected += 2*score*(weights[0,a,0,0]+weights[0,b,0,0])/3
    torch.testing.assert_close(value,expected)
    value.backward()
    assert draws.grad.isfinite().all() and not draws.grad[:,:,2].any()


def test_long_changes_match_four_and_eight_week_lags_with_sparse_labels():
    # Only weeks 1, 5 and 9 align. Week 2 has no partners.
    truth = torch.full((1,12,1,1),float('nan'))
    truth[0,[0,1,4,8],0,0] = torch.tensor([0.,100.,1.,7.])
    weights = torch.arange(1.,13.).reshape_as(truth)
    x = torch.zeros(3,*truth.shape,requires_grad=True)
    loss = change_loss(x,truth,truth.isfinite(),weights,('count',))
    # Absolute log errors in units of log(2) are 1, 2 and 3 respectively.
    expected = ((1+5)+2*(5+9)+3*(1+9))/2
    torch.testing.assert_close(loss,expected*torch.log(torch.tensor(2.)))
    loss.backward()
    assert x.grad.isfinite().all() and not x.grad[:,:,1].any()


def test_curvature_keeps_weekly_mass_and_requires_complete_triples():
    truth = torch.tensor([0.,1.,7.,63.])[None,:,None,None]
    draws = torch.zeros(3,*truth.shape,requires_grad=True)
    # Both second differences are log(2). Each interior label splits its weight.
    weights = torch.tensor([1.,2.,4.,8.]).reshape_as(truth)
    for missing, mass in [(None,15.),(0,11.),(3,4.),(1,0.)]:
        labels = truth.clone()
        if missing is not None:
            labels[:,missing] = float('nan')
        val = change_loss(draws,labels,labels.isfinite(),weights,('count',),curvature_share=1.)
        torch.testing.assert_close(val,mass*torch.log(torch.tensor(2.)))


def test_movement_uses_intact_draws_in_natural_units_before_transforming():
    # Both targets rise by one threshold. The second location lacks a label.
    units = torch.tensor([5.,.0005])[:,None]
    truth = torch.tensor([2.,2.,0.,6.])[None,:,None,None]*units
    truth = truth.repeat(1,1,1,2)
    truth[:,1,:,1] = float('nan')
    x = torch.tensor([[2.,2.,2.,0.],[0.,0.,2.,2.],[0.,2.,2.,0.]])
    draws = (x[:,None,:,None,None]*units).repeat(1,1,1,1,2).requires_grad_()
    weights = torch.tensor([1.,2.,3.,4.])[None,:,None,None].expand_as(truth)
    loss = movement_loss(draws,truth,truth.isfinite(),weights,('count','proportion'))
    d = torch.asinh(torch.tensor([-1.,2.,0.]))
    expected = (d-torch.asinh(torch.tensor(1.))).abs().mean() - (d[:,None]-d[None]).abs().sum()/12
    torch.testing.assert_close(loss,2*10*expected)
    loss.backward()
    assert draws.grad.isfinite().all() and not draws.grad[...,1].any()


def test_weekly_shocks_preserve_each_marginal_variance():
    from chromantis.model.network import GrowthHead
    # Transform a basis of independent innovations. Its Gram matrix is the exact conditional covariance.
    h = torch.zeros(2,1,3,2,8)
    eps = torch.eye(4)[:,None,:,None,None].expand(4,2,4,2,3)
    for rho,learn in [(0.,False),(.8,False),(.475,True)]:
        head = GrowthHead(8,2,0,[1,2,3,4],weekly_noise=True,weekly_rho=0. if learn else rho,learn_rho=learn)
        z = head.weekly_draws(h,eps)
        covariance = torch.einsum('mnhcl,mnkcl->nclhk',z,z)
        t = torch.arange(4)
        desired = rho**(t[:,None]-t).abs()
        torch.testing.assert_close(covariance,desired.expand_as(covariance))


def test_rise_score_separates_common_and_opposing_turns_with_same_state_distributions():
    from chromantis.experiment.training import rise_loss

    # Five low paths and five high paths in each of two draws versus a
    # nationwide swing. Every state's marginal distribution stays the same.
    y = torch.ones(1,4,2,11)*100
    y[:,2:] = 10
    history = torch.ones(1,5,2,11)*100
    history[:,:3] = 50
    mask = torch.ones_like(y,dtype=torch.bool)
    visible = torch.ones_like(history,dtype=torch.bool)
    weight = torch.full_like(y,1/80)
    draws = torch.stack([y.clone(),y.clone()])
    draws[1,:,2:] = 190
    separate = draws.clone()
    separate[...,5:10] = draws.flip(0)[...,5:10]

    def score(x,share):
        return rise_loss(x,y,mask,weight,history,visible,share)

    # With two independent members the fair score for the correctly
    # bracketed observation is zero. Fixed half-up fractions cost 0.5 per cut.
    torch.testing.assert_close(score(draws,0.),score(separate,0.))
    torch.testing.assert_close(score(draws,1.),torch.tensor(0.))
    torch.testing.assert_close(score(separate,1.),torch.tensor(1.))
    # The direct national forecast must never enter this score.
    separate[...,10] = 999
    torch.testing.assert_close(score(separate,.5),torch.tensor(.5))


def test_rise_score_respects_visible_history_thresholds_and_complete_labels():
    from chromantis.experiment.training import rise_loss

    unit = torch.tensor([5.,.0005])[:,None]
    # First location rises only in the four weeks preceding a missing week.
    history = torch.tensor([0.,0.,2.,2.,0.])[None,:,None,None]*unit
    history = history.repeat(1,1,1,4)
    visible = torch.ones_like(history,dtype=torch.bool)
    visible[:,-1] = False
    visible[:,1,:,1] = False
    history[:,:,:,2] *= .49
    truth = torch.tensor([1.,1.,5.,5.])[None,:,None,None]*unit
    truth = truth.repeat(1,1,1,4)
    truth[:,3,:,0] = float('nan')
    draws = torch.zeros(3,*truth.shape,requires_grad=True)
    weight = torch.ones_like(truth)
    loss = rise_loss(draws,truth,truth.isfinite(),weight,history,visible,.5)
    loss.backward()
    assert loss.isfinite() and draws.grad.isfinite().all()
    assert not draws.grad[...,0].any() and not draws.grad[...,1].any()
    # Restore the complete first location. The US and sub-threshold
    # locations are still excluded, with identical units for the two signals.
    truth[:,3,:,0] = 5*unit.squeeze(-1)
    value = rise_loss(draws,truth,truth.isfinite(),weight,history,visible,.5)
    expected = 8*(torch.sigmoid(torch.tensor(16.))-.5 +
                  torch.sigmoid(torch.tensor(8.))-torch.sigmoid(torch.tensor(-8.)))
    torch.testing.assert_close(value,expected)

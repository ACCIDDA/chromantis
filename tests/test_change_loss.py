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

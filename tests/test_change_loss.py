import torch

from chromantis.experiment.training import change_loss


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

import numpy as np
import torch
from chromantis.model.network import ForecastHead
from chromantis.experiment.training import four_week_sum_wis, sum_wis_weights
from chromantis.evaluation.standard import quantile_scores


def test_small_quantiles_order_and_two_spreads():
    head=ForecastHead(8,4,False,'quantile_small')
    q=head(torch.randn(2,4,3,6,8),None,None)
    assert q.shape==(23,2,4,3,6,1)
    assert (q[1:]>q[:-1]).all()
    q.sum().backward()
    assert torch.isfinite(head.shape_gaps.grad).all()


def test_sum_wis_uses_member_alignment_and_excludes_reconstruction():
    draws=torch.tensor([0.,1.,2.,3.])
    x=torch.zeros(4,1,6,6,1,requires_grad=True)
    # Perfect anticorrelation makes every four-week sum identical, despite wide marginals.
    z=x+0
    z[:,:,0:2]=10000
    z[:,0,2,0,0]=draws
    z[:,0,3,0,0]=3-draws
    z[:,0,4,0,0]=draws
    z[:,0,5,0,0]=3-draws
    y=torch.zeros(1,6,6,1);y[:,2:,0]=1.5
    m=torch.ones_like(y,dtype=torch.bool)
    loss=four_week_sum_wis(z,y,m,[-1,0,1,2,3,4])
    assert loss.item()==0
    y[:,5,0]=2.5
    loss=four_week_sum_wis(z,y,m,[-1,0,1,2,3,4])
    expected=quantile_scores(np.full((1,23),6.),np.array([7.])).wis.iloc[0]
    assert np.isclose(loss.item(),expected)
    loss.sum().backward()
    assert torch.isfinite(x.grad).all()
    m[:,2,0]=False
    assert four_week_sum_wis(z,y,m,[-1,0,1,2,3,4]).item()==0


def test_sum_weights_equal_seasons_and_geographies():
    episodes=[]
    for dates,n in [(['2024-12-07','2024-12-14','2024-12-21','2024-12-28'],2),(['2025-12-06','2025-12-13','2025-12-20','2025-12-27'],4)]:
        for _ in range(n):episodes.append(dict(Y=np.ones((4,6,2,3)),target_dates=dates,locations=['A','B','US']))
    w=sum_wis_weights(episodes,[1,2,3,4])
    assert np.isclose(w[:2].sum(),.5) and np.isclose(w[2:].sum(),.5)
    assert np.isclose(w[:,:,:,2].sum(),.2)
    assert np.isclose(w[:,:,:,:2].sum(),.8)


def test_excess_score_uses_visible_history_and_scores_both_sides_of_threshold():
    from types import SimpleNamespace
    from chromantis.experiment.training import excess_score
    # Visible two-week means are 5, 3 and 0. Third location has neither week.
    x = torch.tensor([[99., 99., 99.], [4., 3., float('nan')], [6., 999., 999.]])[None, :, None]
    visible = x < 999
    y = torch.tensor([[0., 7., 3.], [7., 0., float('nan')]])[None, :, None]
    pred = torch.tensor([[2., 2., 0.], [3., 7., 1.]])[None, :, None]
    for direct, members in [(False, 4), (True, 23)]:
        model = SimpleNamespace(config={'direct_quantiles': direct})
        draws = pred.expand(members, -1, -1, -1, -1)
        score = excess_score(model, draws, y, y.isfinite(), x, visible, 2)
        expected = torch.log(torch.tensor([[1., 2., 4.], [8./6, 2., 1.]]))
        torch.testing.assert_close(score[0, :, 0], expected)
        full = excess_score(model, draws, y, y.isfinite(), x, visible, 0)
        torch.testing.assert_close(full, (pred.log1p() - y.log1p()).abs().nan_to_num())


def test_continuation_score_uses_paired_paths_and_requires_both_fortnights():
    from chromantis.experiment.training import continuation_loss
    # One rising draw, one falling draw. Each exactly represents one possible observation.
    # The unbiased two-member estimate equals zero if either draw is observed.
    paths = torch.tensor([[0., 0., 3., 3.], [3., 3., 0., 0.]])[:, None, :, None]
    truth = paths[0]
    mask = torch.ones_like(truth, dtype=torch.bool)
    weights = torch.full_like(truth, .25)
    assert abs(continuation_loss(paths, truth, mask, weights)) < 1e-6
    flat = paths.clone()
    flat[:, :, 2:] = paths.flip(0)[:, :, 2:]
    # Identical weekly marginals, different continuation probabilities.
    assert continuation_loss(flat, truth, mask, weights) > 1
    mask[:, 2] = False
    assert continuation_loss(flat, truth, mask, weights) == 0


def test_extended_paths_keep_requested_weekly_and_reconstruction_weights():
    from chromantis.experiment.training import objective_weights
    from chromantis.problem import Problem
    from chromantis.model.scenario import Scenario
    p = Problem.load('problems/us-flu-12week-coverage.json')
    scenario = Scenario(tail_share=.2, reconstruction_labels=True, history_source='artificial', joint_weight=.1)
    h = np.array(p.model_horizons(scenario))
    batch = []
    for year in (2023, 2024):
        dates = np.datetime64(f'{year}-11-04') + 7*h
        labels = np.ones((len(h), 2, 2, 3))
        if year == 2023:
            labels[-3:, :, 1, 0] = 0
        batch.append(dict(Y=labels, target_dates=dates, target_values=labels[:, :, 0], locations=['AK','NC','US']))
    w = objective_weights(batch, p, scenario, [0, 1])
    assert np.allclose(w[:, h <= 0].sum((1, 2, 3)), .05)
    assert np.allclose(w[:, (h >= 1) & (h <= 4)].sum((1, 2, 3)), .4)
    assert np.allclose(w[:, h > 4].sum((1, 2, 3)), .1)
    assert w[0, -3:, :, 0].sum() == 0

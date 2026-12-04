"""A paired observation model of a single sampled flu activity curve.

Activity is on an ED log-odds scale. Admissions follow positive activity through
a causal mixture of lags 0, 1 and 2. Each signal retains its own corrected level
at its own latest observed week; neither a stale count nor a reporting gap moves
the anchor to time zero. There is no single-peak or monotonicity constraint.
"""
import torch
from torch import nn


def observe_wave(log_activity, lag_weights, drift, history, available, horizons, units):
    """Convert [M,N,P+2+max(H),L] activity to native-unit paired forecasts.

    Activity starts at week -P-1, two weeks before the earliest history cell.
    A half-count offset allows growth from zero; it cancels for a flat curve.
    The common activity scale cancels in both observation equations.
    """
    members, n, _, locations = log_activity.shape
    p = history.shape[1]
    # Compute the admission convolution in log space; never exponentiate a
    # free latent level. Index zero below is history week -P+1.
    delayed = torch.stack([log_activity[:, :, 2-k:log_activity.shape[2]-k] for k in range(3)], -1)
    log_admissions = torch.logsumexp(delayed + lag_weights.clamp_min(1e-30).log()[None, :, None], -1)
    current = log_activity[:, :, 2:]
    weeks = torch.arange(1-p, max(horizons)+1, device=history.device, dtype=history.dtype)
    log_admissions = log_admissions + drift[None, :, None] * weeks[None, None, :, None]
    forecast_indices = torch.as_tensor(horizons, device=history.device) + p - 1
    outputs = []
    for channel, unit in enumerate(units):
        mask = available[:, :, channel].bool()
        last = (mask * torch.arange(1, p+1, device=history.device)[None, :, None]).argmax(1)
        level = history[:, :, channel].gather(1, last[:, None]).squeeze(1)
        level = torch.where(mask.any(1), level, level.new_full((), 1. if unit == 'count' else .001))
        response = log_admissions if unit == 'count' else current
        base = response.gather(2, last[None, :, None].expand(members, -1, -1, -1))
        change = (response[:, :, forecast_indices] - base).clamp(-12, 12)
        if unit == 'count':
            predicted = ((level.clamp_min(0)[None, :, None] + .5) * change.exp() - .5).clamp_min(0)
        else:
            predicted = torch.sigmoid(torch.logit(level.clamp(.0001, .9999))[None, :, None] + change)
        outputs.append(predicted)
    return torch.stack(outputs, 3)


class SharedWave(nn.Module):
    def __init__(self, width, latent, local, decoder, blocks, kind):
        super().__init__()
        from .network import ForecastHead
        self.kind = kind
        self.time = nn.Linear(1, width)
        self.norm = nn.LayerNorm(width)
        self.curve = ForecastHead(width, latent, local, decoder, blocks)
        if kind != 'instant':
            self.lags = nn.Linear(width, 3)
            nn.init.zeros_(self.lags.weight)
            nn.init.zeros_(self.lags.bias)
        if kind == 'lagged_drift':
            self.severity = nn.Linear(width, 1)
            nn.init.zeros_(self.severity.weight)
            nn.init.zeros_(self.severity.bias)

    def forward(self, context, z, local_z, history, available, horizons, units):
        p = history.shape[1]
        time = torch.arange(-p-1, max(horizons)+1, device=context.device, dtype=context.dtype)
        h = self.norm(context[:, None, :, None] + self.time(time[:, None] / 4)[None, :, None, None])
        activity = self.curve(h, z, local_z).squeeze(-1).squeeze(-1)
        lag_weights = (self.lags(context).softmax(-1) if self.kind != 'instant' else
                       context.new_tensor([1., 0., 0.]).expand(*context.shape[:2], 3))
        # At most approximately 5% weekly change in admissions per unit activity.
        drift = .05 * self.severity(context).squeeze(-1).tanh() if self.kind == 'lagged_drift' else context.new_zeros(context.shape[:2])
        return observe_wave(activity, lag_weights, drift, history, available, horizons, units)

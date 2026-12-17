"""Census 2024 state internal points; geographic proxies, not observed travel flows."""
import json
from pathlib import Path
import torch
from torch import nn

COORDINATES = json.loads(Path(__file__).with_name('state_coordinates.json').read_text())
LOCAL_US = ('neighbors_us', 'adaptive_neighbors_us')
GEOGRAPHIC = ('neighbors', 'distance', 'gravity', *LOCAL_US)

class GeographicMessage(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.project = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2 * width, width) if kind == 'gravity' else None
        if kind == 'adaptive_neighbors_us':
            # Start at the equal blend without changing any other random initialization.
            self.affinity = nn.Parameter(torch.zeros(width))
            self.local_bias = nn.Parameter(torch.zeros(()))

    def forward(self, context, observed, locations, populations):
        points = context.new_tensor([COORDINATES.get(loc, [0., 0.]) for loc in locations]) * (torch.pi / 180)
        lat, lon = points[:, 0], points[:, 1]
        a = ((lat[:, None] - lat[None]) / 2).sin().square() + lat[:, None].cos() * lat[None].cos() * ((lon[:, None] - lon[None]) / 2).sin().square()
        distance = 6371 * 2 * a.clamp(0, 1).sqrt().asin()
        allowed = context.new_tensor([loc != 'US' for loc in locations], dtype=torch.bool)
        eligible = allowed[:, None] & allowed[None] & ~torch.eye(len(locations), device=context.device, dtype=torch.bool)
        if self.kind in ('neighbors', *LOCAL_US):
            nearest = distance.masked_fill(~eligible, float('inf')).topk(min(4, len(locations)), largest=False).indices
            weights = torch.zeros_like(distance).scatter_(1, nearest, 1) * eligible
        else:
            weights = torch.exp(-distance / 750) * eligible
            if self.kind == 'gravity':
                population = context.new_tensor([populations[loc] for loc in locations])
                weights = weights * population[None].sqrt()
        weights = weights[None] * observed[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        near = torch.bmm(weights, context)
        if self.kind in LOCAL_US and 'US' in locations:
            us = locations.index('US')
            national = context[:, us:us+1]
            has_us = observed[:, us:us+1, None]
            has_near = weights.sum(-1, keepdim=True) > 0
            w = .5
            if self.kind == 'adaptive_neighbors_us':
                # A single weight per state and issue. A positive coefficient favors
                # neighbors when their encoded history is closer to the state's.
                distance_gap = (context-national).abs() - (context-near).abs()
                w = torch.sigmoid((distance_gap @ self.affinity + self.local_bias).unsqueeze(-1))
            blend = national + w * (near-national)
            near = torch.where(has_us, torch.where(has_near, blend, national), near)
        message = self.project(near)
        if self.gate is not None:
            message = message * torch.sigmoid(self.gate(torch.cat((context, message), -1)))
        return context + message

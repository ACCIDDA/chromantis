"""Retrieve four-week changes from other training seasons using a six-week observed prefix."""
import numpy as np
import torch
from torch import nn

from chromantis.dataset.cv import season
from chromantis.dataset.episodes import calendar
from .geographic import COORDINATES


def exclusions(episodes, device):
    # At season boundaries, exclude both seasons touching the query or its labels.
    return torch.tensor([[int(season(day)[:4]) for day in (e['context_dates'][-6], e['target_dates'][-1])]
                         for e in episodes], device=device)


def neighbors(locations):
    points = np.deg2rad([COORDINATES.get(s, [0.,0.]) for s in locations])
    lat,lon = points.T
    d = np.sin(np.subtract.outer(lat,lat)/2)**2 + np.outer(np.cos(lat),np.cos(lat))*np.sin(np.subtract.outer(lon,lon)/2)**2
    np.fill_diagonal(d,np.inf)
    d[:,locations.index('US')] = np.inf
    return torch.as_tensor(d.argsort(axis=1)[:,:4])


def prefix(x, valid, phase, near):
    # [batch, week, state] in log1p units. Require the complete local history and two neighbors.
    ok = valid.all(1)
    a,b,c = x.reshape(len(x),3,2,-1).mean(2).unbind(1)
    growth = (c-b)/2
    visible = ok[:,near]
    n = visible.sum(-1)
    g = growth[:,near].masked_fill(~visible,0)
    mean = g.sum(-1)/n.clamp_min(1)
    sd = ((g-mean[...,None]).square().masked_fill(~visible,0).sum(-1)/n.clamp_min(1)).sqrt()
    z = torch.stack((x[:,-1],c,growth,growth-(b-a)/2,mean,sd),-1)
    return torch.cat((z,phase[:,None,:2].expand(-1,z.shape[1],-1)),-1), ok & (n>=2)


def units(locations,populations):
    return torch.tensor([[populations[loc]/500000 for loc in locations],[.001]*len(locations)],dtype=torch.float32)


def build_library(dates, truth, locs, populations):
    """Use only finalized, visible cells in the current training split, including during epoch selection."""
    d = np.array(dates,dtype='datetime64[D]')
    years = np.array([int(season(s)[:4]) for s in dates])
    starts = np.flatnonzero(((d[9:]-d[:-9]).astype(int)==63) & (years[9:]==years[:-9]))
    ix = starts[:,None] + np.arange(10)
    phase = torch.as_tensor(calendar([dates[i+5] for i in starts]))
    norm = units(locs,populations)
    near = neighbors(locs)
    result = []
    for c in range(2):
        v = torch.as_tensor(truth[ix,c,0]).clamp_min(0).div(norm[c]).log1p()
        ok = torch.as_tensor(truth[ix,c,1]).bool()
        z, usable = prefix(v[:,:6],ok[:,:6],phase,near)
        usable[:,locs.index('US')] = False
        i,l = torch.where(usable & ok[:,6:].all(1))
        if len(i)<128:
            raise ValueError('Too few complete training paths')
        change = v[i,6:,l]-v[i,5,l,None]
        result.append(torch.cat((z[i,l],change,torch.as_tensor(years[starts],dtype=v.dtype)[i,None]),1))
    return result


def retrieve(z, bank, exclude):
    # Standardize and search only eligible rows. One neighbor set supplies all four changes.
    b,l,_ = z.shape
    eligible = torch.ones((b,len(bank)),device=z.device,dtype=torch.bool)
    if exclude is not None:
        eligible = (bank[None,:,12,None]!=exclude[:,None]).all(-1)
    w = eligible.float()/eligible.sum(1,keepdim=True).clamp_min(1)
    x = bank[:,:8]
    variance = (w@x.square()-(w@x).square()).clamp_min(1e-6)
    # Expanded squared distances avoid a [batch,state,library,feature] tensor.
    dist = ((z.square()/variance[:,None]).sum(-1,keepdim=True) + (variance.reciprocal()@x.square().T)[:,None]
            - 2*(z/variance[:,None])@x.T).clamp_min(0)
    dist = dist.masked_fill(~eligible[:,None],torch.inf)
    d,ix = dist.topk(128,largest=False,sorted=False)
    found = torch.isfinite(d).all(-1)
    d = d.masked_fill(~found[...,None],0)
    wt = (-d/d.mean(-1,keepdim=True).clamp_min(1e-6)).softmax(-1)
    changes = bank[ix,8:12]
    mean = (wt[...,None]*changes).sum(2)
    sd = (wt[...,None]*(changes-mean[:,:,None]).square()).sum(2).sqrt()
    return torch.cat((mean,sd),-1), found


class Continuations(nn.Module):
    def __init__(self, mode, sizes, locations, populations, width):
        super().__init__()
        self.mode = mode
        self.us = locations.index('US')
        self.register_buffer('near',neighbors(locations))
        self.register_buffer('unit',units(locations,populations))
        for c,n in enumerate(sizes):
            self.register_buffer(f'paths{c}',torch.zeros(n,13))
        # Same initial predictions and random draws as the unmodified forecaster.
        with torch.random.fork_rng(devices=[]):
            self.project = nn.Linear(2*(8+8+1),width,bias=False)
            nn.init.zeros_(self.project.weight)

    def forward(self, raw, valid, phase, exclude):
        if self.training and exclude is None:
            raise ValueError('Training queries must exclude their own seasons')
        fields = []
        for c in range(2):
            ok = valid[:,-6:,c]
            v = raw[:,-6:,c].masked_fill(~ok,0).clamp_min(0).div(self.unit[c]).log1p()
            z, present = prefix(v,ok,phase,self.near)
            present[:,self.us] = False
            if self.mode=='paths':
                future, found = retrieve(z,getattr(self,f'paths{c}'),exclude)
                future = future.masked_fill(~found[...,None],0)
            else:
                future = torch.zeros_like(z)
            fields.append(torch.cat((z,future,present[...,None]),-1).masked_fill(~present[...,None],0))
        return self.project(torch.cat(fields,-1))

"""Pretrain the flu encoder on paired source histories with temporary forecasting heads."""
import json

import numpy as np
import torch
from torch import nn

from chromantis.dataset.episodes import calendar
from chromantis.model.network import ED_BOUNDS


def historical_pair(data, locations, lookback, source):
    """Keep paired observations together. Never fill a missing state or jump a calendar gap."""
    dates = data['dates'].astype('datetime64[D]')
    if dates.max()>=np.datetime64('2022-08-01') or not (np.diff(dates).astype(int)==7).all():
        raise ValueError('Historical source dates must be weekly and before August 2022')
    lab, ili, rate = (data[k] for k in ('positivity','matched','flusurv'))
    use = np.isfinite(lab) & np.isfinite(ili)
    if source.startswith('matched_'):
        use &= np.isfinite(rate)
    first = rate if source=='matched_rate_pair' else lab
    v = np.full((len(dates),2,len(locations)),np.nan,dtype=np.float32)
    index = {s.upper():i for i,s in enumerate(data['locations'])}
    for l,loc in enumerate(locations):
        if loc not in index:
            continue
        k = index[loc]
        ok = use[:,k]
        if not ok.any():
            continue
        # A fourth-root rate or fraction scaled by its own state Q95, and centered logit ILI.
        # Both transformations follow the modern encoder's input conventions.
        x = first[ok,k]**.25
        y = ili[ok,k].clip(*ED_BOUNDS)
        y = np.log(y/(1-y))
        v[ok,0,l] = x/max(.001,np.quantile(x,.95))
        v[ok,1,l] = (y-y.mean())/max(.1,y.std())
    start = np.arange(len(dates)-lookback-3)
    spans = start[:,None]+np.arange(lookback+4)
    return v[spans],dates[start+lookback-1].astype(str)


def simulated_pair(data, locations, lookback, source):
    """Cut windows inside each simulated year before pooling independent years."""
    values = data[source]
    days = data['days'].astype('datetime64[D]')
    names = list(data['locations'])
    if (values.shape[1:]!=(len(days),2,len(names)) or len(days)<lookback+4
            or not (np.diff(days).astype(int)==7).all() or len(set(names))!=len(names)):
        raise ValueError('Expected simulated seasons of paired weekly signals')
    values = np.take(values,[names.index(k) for k in locations],axis=-1)
    start = np.arange(len(days)-lookback-3)
    spans = start[:,None]+np.arange(lookback+4)
    x = values[:,spans].reshape(-1,lookback+4,2,len(locations))
    return x,np.tile(days[start+lookback-1].astype(str),len(values))


def batches(model, train, problem, scenario, device):
    from .training import to_tensors

    locs = list(train[0]['locations'])
    source = scenario.ili_series
    p = scenario.lookback
    if source=='modern_pair':
        v,a,y,m,cal,_ = to_tensors(train,device)
        h = problem.future_indices(scenario)
        raw = torch.cat([v,y[:,h]],1)
        seen = torch.cat([a,m[:,h]],1).bool()
        population = raw.new_tensor([model.config['populations'][loc] for loc in locs])
        z = model._model_space(raw,population,[0,1])
    else:
        with np.load(scenario.ili_path) as data:
            reader = simulated_pair if source in ('winter_pair','varied_pair','async_pair') else historical_pair
            values,days = reader(data,locs,p,source)
        cal = torch.as_tensor(calendar(days),device=device)
        z = torch.as_tensor(values,device=device)
        seen = z.isfinite()
    z = torch.where(seen,z,0.)
    x = torch.stack((z[:,:p],seen[:,:p].float()),dim=3)
    # Supervise a state/source only when some of its own history is present.
    keep = seen[:,p:] & seen[:,:p].any(1,keepdim=True)
    use = keep.any((1,2,3))
    if not use.any():
        raise ValueError('No observed source histories with forecast labels')
    return x[use],cal[use],z[use,p:],keep[use]


def pretrain(model,train,problem,scenario,seed,device):
    if problem.targets!=('nhsn_flu_admissions','nssp_flu_proportion') or problem.horizons!=(1,2,3,4):
        raise ValueError('Paired transfer requires four flu forecasts')
    x,cal,y,mask = batches(model,train,problem,scenario,device)
    locations = list(train[0]['locations'])
    # These two heads identify the sources. Discard both after pretraining so
    # neither past ILI nor surveillance rates ever train the admission decoder.
    heads = nn.ModuleList([nn.Linear(scenario.width,4) for _ in range(2)]).to(device)
    params = list(model.parameters()) + list(heads.parameters())
    optimizer = torch.optim.Adam(params,lr=scenario.lr,weight_decay=scenario.weight_decay)
    rng = np.random.default_rng(seed+31000)
    model.train()
    for _ in range(scenario.ili_steps):
        ids = torch.as_tensor(rng.choice(len(x),min(scenario.batch_size,len(x)),replace=False),device=device)
        optimizer.zero_grad(set_to_none=True)
        h = model._forward(x[ids],cal[ids],locations=locations,source_context=True)
        pred = torch.stack([head(h[:,:,i]) for i,head in enumerate(heads)],2).permute(0,3,2,1)
        err = nn.functional.smooth_l1_loss(pred,y[ids],reduction='none',beta=.1)
        observed = mask[ids]
        loss = ((err*observed).sum((0,1,3))/observed.sum((0,1,3)).clamp_min(1)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
        optimizer.step()
    print(json.dumps(dict(phase='source_pretrain',source=scenario.ili_series,steps=scenario.ili_steps,
                          issues=len(x),observations=mask.sum((0,1,3)).tolist(),last_loss=loss.item())),flush=True)

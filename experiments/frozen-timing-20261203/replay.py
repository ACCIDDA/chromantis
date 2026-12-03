"""Weekly as-of timing replay. Run from the repository root on Longleaf."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from chromantis.dataset import cv
from chromantis.dataset.build import for_hub, load
from chromantis.dataset.episodes import calendar, episodes
from chromantis.evaluation.quantiles import LEVELS
from chromantis.experiment.provenance import sha256
from chromantis.model.network import load_model
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

PANEL = Path("data/processed/panel-coverage.npz")
HUB = Path("production/hubs/FluSight-forecast-hub")
OUT = Path("output/frozen-timing-20261203")
SHIFTS = np.array([-4, -2, 0, 2, 4])
PRIOR = np.exp(-0.5 * (SHIFTS / 2) ** 2)
PRIOR /= PRIOR.sum()
SEEDS = [44, 45]
METHODS = ["Actual date", "Fixed timing mixture", "Updated timing", "Damped growth", "FluSight ensemble"]


def forecasts(paths, panel, problem, season, train, digest):
    per_seed, provenance = [], []
    for seed, fold in zip(SEEDS, paths, strict=True):
        saved = torch.load(fold / "model.pt", map_location="cpu", weights_only=False)
        meta = saved["metadata"]
        scenario = Scenario.from_string(meta["scenario"])
        assert meta["dataset_sha256"] == digest and meta["seed"] == seed
        assert meta["held_out_season"] == season and meta["fold"]["training_seasons"] == train
        assert not scenario.error_reference and scenario.annual_calendar
        donors = (meta["reporting_errors"] or {}).get("donor_origins", [])
        assert all(cv.season(d) in train for d in donors)
        model = load_model(saved).eval()
        assert model.config["direct_quantiles"] and scenario.covariate_set == "none"
        # With the entire lookback vintaged, missing reports stay missing.
        eps = episodes(panel, problem, problem.targets, scenario.lookback, "vintaged",
                       asof_weeks=scenario.lookback, require_labels=False)
        eps = [e for e in eps if cv.season(e["target_dates"][0]) == season
               and pd.Timestamp(e["forecast_cutoff_utc"]).tz_convert("America/New_York").date().isoformat() == e["issuance"]]
        with (fold / "nowcaster.pkl").open("rb") as stream:
            corrector = pickle.load(stream)
        if corrector:
            assert set(corrector.training_seasons) <= set(train)
        inputs = corrector.apply_batch(eps) if corrector else eps
        rows = []
        with torch.inference_mode():
            for e in inputs:
                values = torch.from_numpy(e["values"]).unsqueeze(0).expand(len(SHIFTS), -1, -1, -1)
                valid = torch.from_numpy(e["available"]).unsqueeze(0).expand_as(values)
                dates = [(date.fromisoformat(e["context_dates"][-1]) + timedelta(weeks=int(s))).isoformat() for s in SHIFTS]
                # The optional reporting correction above always saw the true date.
                q = model(values=values, available=valid, calendar=torch.from_numpy(calendar(dates)),
                          locations=list(e["locations"])).numpy()
                rows.append(q[:, :, problem.future_indices(scenario), 0, :].transpose(1, 2, 3, 0))
        per_seed.append(rows)
        provenance.append(dict(seed=seed, checkpoint=str(fold), sha256=sha256(fold / "model.pt"),
                               scenario=meta["scenario"], training_seasons=train,
                               reporting_donor_seasons=sorted(set(cv.season(d) for d in donors))))
    # Equal-weight quantile averages across the two seeds, identical for all timing arms.
    return eps, np.mean(per_seed, axis=0), provenance


def mixture(q, weights):
    """Invert the mixture of linearly interpolated quantile functions with capped tails."""
    # q is [offset, horizon, location, level]. Bisection also handles point masses.
    low = np.broadcast_to(q[..., 0].min(0)[..., None], q.shape[1:]).copy()
    high = np.broadcast_to(q[..., -1].max(0)[..., None], q.shape[1:]).copy()
    for _ in range(27):
        mid = (low + high) / 2
        cdf = np.zeros(mid.shape)
        for component, weight in zip(q, weights, strict=True):
            if not weight:
                continue
            # Search each location/horizon quantile vector at its candidate values.
            idx = (mid[..., None] >= component[..., None, :]).sum(-1)
            j = np.clip(idx - 1, 0, len(LEVELS) - 2)
            left = np.take_along_axis(component, j, -1)
            width = np.take_along_axis(component, j + 1, -1) - left
            frac = np.divide(mid - left, width, out=np.zeros_like(mid), where=width > 0)
            part = LEVELS[j] + frac * (LEVELS[j + 1] - LEVELS[j])
            cdf += weight * np.where(idx == 0, 0, np.where(idx == len(LEVELS), 1, part))
        above = cdf >= LEVELS
        high = np.where(above, mid, high)
        low = np.where(above, low, mid)
    return high


def interval_score(q, y):
    error = y[..., None] - q
    return 2 * np.maximum(LEVELS * error, (LEVELS - 1) * error).mean(-1)


def growth_center(last, previous, lead):
    # Two-week log trend, halved progressively with a two-week half-life.
    return np.log1p(last) + (np.log1p(last) - np.log1p(previous)) / 2 * sum(2 ** (-k / 2) for k in range(lead))


def growth_residuals(panel, train, states):
    dates = np.array([cv.season(str(d)) for d in panel["dates"]])
    series = panel["targets"][:, states, list(panel["target_names"]).index("nhsn_flu_admissions")]
    widths = {}
    for lead in range(1, 7):
        i = np.arange(2, len(series) - lead)
        i = i[np.isin(dates[i], train) & (dates[i] == dates[i - 2]) & (dates[i] == dates[i + lead])]
        errors = np.log1p(series[i + lead]) - growth_center(series[i], series[i - 2], lead)
        widths[lead] = np.nanquantile(errors, LEVELS) - np.nanmedian(errors)
    return widths


def growth(e, widths):
    history = np.where(e["available"][:, 0], e["values"][:, 0], np.nan)
    q = np.full((4, history.shape[1], len(LEVELS)), np.nan)
    for age in (2, 1, 0):
        last, prev = history[-1 - age], history[-3 - age]
        valid = np.isfinite(last + prev)
        for h in range(4):
            lead = age + h + 1
            center = growth_center(last[valid], prev[valid], lead)
            q[h, valid] = np.maximum(0, np.expm1(center[:, None] + widths[lead]))
    return q


def timing_weights(e, past, states):
    # Only reports aged 2–5 weeks, as they existed on THIS Wednesday.
    # The four target weeks get equal weight, irrespective of state coverage.
    losses = []
    for age in range(2, 6):
        observed = np.where(e["available"][-1-age, 0], e["values"][-1-age, 0], np.nan)
        by_horizon = []
        for q, support in past.get(e["context_dates"][-1-age], []):
            mask = states & support & np.isfinite(observed)
            if mask.any():
                by_horizon.append(interval_score(np.log1p(q[:, mask]), np.log1p(observed[mask])).mean(-1))
        if by_horizon:
            losses.append(np.mean(by_horizon, axis=0))
    if not losses:
        return PRIOR.copy(), 0
    losses = np.asarray(losses)
    # One 0.10 log-WIS advantage in one target week multiplies prior odds by e.
    penalty = (losses - losses.min(axis=1, keepdims=True)).sum(0) / 0.10
    weights = PRIOR * np.exp(-penalty)
    return weights / weights.sum(), len(losses)


def ensemble(e, loc_codes):
    dates = e["target_dates"]
    path = HUB / "model-output/FluSight-ensemble" / f"{dates[0]}-FluSight-ensemble.csv"
    shape = (4, len(loc_codes), len(LEVELS))
    if not path.exists():
        return np.full(shape, np.nan)
    frame = pd.read_csv(path, dtype={"location": str, "output_type_id": str})
    frame = frame[(frame.target == "wk inc flu hosp") & (frame.output_type == "quantile") & frame.horizon.isin(range(4))].copy()
    assert (frame.target_end_date == frame.horizon.map(dict(enumerate(dates)))).all()
    frame["level"] = frame.output_type_id.astype(float)
    index = pd.MultiIndex.from_product([range(4), loc_codes, LEVELS], names=["horizon", "location", "level"])
    return frame.set_index(index.names).value.reindex(index).to_numpy().reshape(shape)


def run_season(name, season, train, experiment, recipe, panel, digest):
    problem = Problem.load("problems/us-flu-forward-2024-25-coverage.json")
    paths = []
    for s in SEEDS:
        candidates = sorted((experiment / recipe / f"s{s}").glob(f"attempt-*/eval_{season}/model.pt"))
        paths.append(candidates[-1].parent)
    eps, quantiles, provenance = forecasts(paths, panel, problem, season, train, digest)
    locs = np.asarray(eps[0]["locations"])
    codes = pd.read_csv(HUB / "auxiliary-data/locations.csv", dtype=str).set_index("abbreviation").location
    states = locs != "US"
    widths = growth_residuals(panel, train, states)
    season_weeks = [i for i, d in enumerate(panel["dates"]) if cv.season(str(d)) == season]
    truth = panel["targets"][season_weeks, :, list(panel["target_names"]).index("nhsn_flu_admissions")]
    peak = panel["dates"][np.array(season_weeks)[np.nan_to_num(truth, nan=-1).argmax(0)]]
    winter = int(season[:4])
    thanksgiving = date(winter, 11, 1)
    thanksgiving += timedelta(days=(3-thanksgiving.weekday()) % 7 + 21)
    holidays = [thanksgiving, date(winter, 12, 25), date(winter+1, 1, 1)]
    past, rows, history = {}, [], []
    for e, q in zip(eps, quantiles, strict=True):
        w, n = timing_weights(e, past, states)
        g = growth(e, widths)
        support = np.isfinite(g[0, :, 0])
        for h, target in enumerate(e["target_dates"]):
            past.setdefault(target, []).append((q[:, h], support))
        ref = date.fromisoformat(e["target_dates"][0])
        if not date(winter, 10, 1) <= ref <= date(winter+1, 5, 31):
            continue
        hub = ensemble(e, codes.loc[locs])
        # Only dates/cells actually forecast by the hub and observable by the growth baseline.
        mask = e["target_available"][:, 0] & states & support & np.isfinite(hub).all(-1)
        if not mask.any():
            continue
        history.append(dict(model=name, season=season, issuance=e["issuance"], evidence_weeks=n,
                            mean_offset_weeks=np.dot(w, SHIFTS), **{f"weight_{s}":v for s,v in zip(SHIFTS,w)}))
        y = e["target_values"][:, 0].astype(float)
        h, loc = np.where(mask)
        dates = np.asarray(e["target_dates"], dtype="datetime64[D]")
        holiday = min(abs((ref-d).days) for d in holidays) <= 7
        peak_window = np.abs((peak[loc] - np.datetime64(ref)).astype(int)) <= 21
        direction_known = mask[0] & mask[3] & (y[3] != y[0])
        for method, pred in zip(METHODS, [q[2], mixture(q, PRIOR), mixture(q,w), g, hub], strict=True):
            pred = np.maximum(0, np.floor(pred + .5)) if method != METHODS[-1] else pred
            assert np.isfinite(pred[mask]).all() and (np.diff(pred[mask], axis=-1) >= -1e-5).all()
            med = pred[..., 11]
            turns_down = med[3] < med[0]
            rows.append(pd.DataFrame(dict(model=name, season=season, issuance=e["issuance"], reference=str(ref),
                target_date=dates[h], state=locs[loc], horizon=h, method=method, observed=y[h,loc],
                median=med[h,loc], wis=interval_score(pred[mask],y[mask]),
                log_wis=interval_score(np.log1p(pred[mask]),np.log1p(y[mask])),
                cover90=(y[mask]>=pred[mask, 2]) & (y[mask]<=pred[mask,-3]),
                peak_window=peak_window, holiday=holiday,
                ordinary_growth=(~peak_window)&(not holiday)&(y[3,loc]>y[0,loc])&direction_known[loc],
                observed_direction=np.where((h==0)&direction_known[loc],np.sign(y[3,loc]-y[0,loc]),0),
                forecast_decline=turns_down[loc])))
    return pd.concat(rows), history, provenance


def summarize(cells):
    parts = []
    for label, d in [("All",cells), ("Within 3 weeks of state peak",cells[cells.peak_window]),
                     ("Holiday",cells[cells.holiday]), ("Ordinary growth",cells[cells.ordinary_growth])]:
        for (model,season,method), g in d.groupby(["model","season","method"],sort=False):
            rising = g[g.observed_direction==1]
            falling = g[g.observed_direction==-1]
            parts.append(dict(model=model,season=season,period=label,method=method,
                cells=len(g),issuances=g.issuance.nunique(),wis=g.wis.mean(),log_wis=g.log_wis.mean(),
                cover90=g.cover90.mean(),rising=len(rising),false_decline=rising.forecast_decline.mean(),
                falling=len(falling),missed_decline=(~falling.forecast_decline).mean()))
    return pd.DataFrame(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,default=Path("../nowcast-20261113/data/experiments"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    panel=for_hub(load(PANEL),"flusight")
    digest=sha256(PANEL)
    experiments=[
        ("Revised history","2024-2025",Path("data/experiments/flu-timing-frozen24"),"edbb796bfe31"),
        ("Revised history","2025-2026",args.campaign/"flu-s-frozen","edbb796bfe31"),
        ("Artificial preliminary history","2025-2026",args.campaign/"flu-s-r19","4e4eec8c05b3")]
    rows, weights, fits=[],[],[]
    for name,season,exp,recipe in experiments:
        train=[f"{y}-{y+1}" for y in range(2022,int(season[:4]))]
        frame, history, provenance=run_season(name,season,train,exp,"mlp-pathogen-scheduled_final-"+recipe,panel,digest)
        rows.append(frame)
        weights.extend(history)
        fits.extend(provenance)
        print(name, season, len(history), flush=True)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    cells=pd.concat(rows,ignore_index=True)
    cells.to_parquet(out/"scores.parquet",index=False)
    pd.DataFrame(weights).to_csv(out/"timing-weights.csv",index=False)
    (out/"checkpoints.json").write_text(json.dumps(fits,indent=2)+"\n")
    summary=summarize(cells)
    summary.to_csv(out/"ranking.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout="constrained")
    for ax,(name,season,_,_) in zip(axes,experiments):
        s=summary[(summary.model==name)&(summary.season==season)&(summary.period=="All")].set_index("method").loc[METHODS]
        ratio=s.log_wis/s.loc["Actual date","log_wis"]
        ax.barh(range(5),ratio,color=["#607485","#a1b3bf","#247568","#cca35c","#414e69"])
        ax.axvline(1,color="black",lw=.8)
        ax.set_yticks(range(5),METHODS)
        for j,v in enumerate(ratio): ax.text(v+.013,j,f"{v:.3f}",va="center",fontsize=9)
        ax.set_xlim(0,max(1.25,ratio.max()+.16))
        ax.set_title(f"{season} admissions\n{name}",fontsize=11)
        ax.set_xlabel("Log WIS / actual-date model")
    axes[0].invert_yaxis()
    fig.suptitle("Frozen timing replay on matched state forecasts   ·   lower is better")
    fig.savefig(out/"timing-replay.png",dpi=175)
    print(summary[summary.period=="All"].to_string(index=False))


if __name__=="__main__":
    main()

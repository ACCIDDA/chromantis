"""Exploratory flu ensemble rule using only ED reports available at the forecast deadline."""
from collections import defaultdict

import numpy as np

from summarize import STATE_NAMES
from chromantis.dataset import cv
from chromantis.dataset.build import for_hub
from chromantis.dataset.episodes import episodes
from chromantis.experiment.fit import evaluation_bank, forecast_labels, vintage


def activity(e, lag=0):
    """Median four-week flu ED share over states with four available reports."""
    c = e['input_names'].index('nssp_flu_proportion')
    window = slice(-4 - lag, -lag or None)
    if len(e['context_dates']) < 4 + lag:
        raise ValueError('Four complete ED weeks are required before the lag')
    states = np.isin(e['locations'], list(STATE_NAMES)) & e['available'][window, c].all(0)
    if states.sum() < 26:
        return np.nan
    return np.median(e['values'][window, c][:, states].mean(0))


def unusual(panel, problem, scenario, held_out, lag=0):
    """Return one decision per reference date and reporting draw. Never use future labels."""
    if lag not in (0, 1):
        raise ValueError('Expected the newest or previous report week')
    keep = np.isin(cv.week_roles(panel['dates'], problem, scenario, held_out), ['fit', 'validation'])
    train = cv.training_seasons(problem, scenario, held_out)
    def week(day, season):
        return (np.datetime64(day) - np.datetime64(problem.fold_start(season))).astype(int) // 7

    # Same time of year, allowing two weeks either way. Use only the training panel.
    reference = defaultdict(dict)
    for e in episodes(cv.masked(panel, keep), problem, problem.targets, 4, 'scheduled_final',
                      horizons=(1,), require_labels=False):
        day = e['context_dates'][-1]
        season = cv.season(day)
        if season in train and np.isfinite(level := activity(e)):
            reference[season][week(day, season)] = level

    if problem.evaluation_inputs == 'reported':
        # The original forecasts fill archive gaps. The decision does not see those fills.
        current = episodes(for_hub(panel, 'flusight'), problem, problem.targets, 4 + lag, 'archived',
                           horizons=(1,), require_labels=False)
        bank = None
    elif problem.evaluation_inputs == 'prescribed':
        current = forecast_labels(problem, scenario, cv.score_episodes(panel, problem, scenario, held_out))
        bank = evaluation_bank(panel, problem, scenario, held_out, keep)
    else:
        raise ValueError('Expected archived or simulated reports')

    for draw in range(problem.evaluation_draws):
        decisions = {}
        for e in vintage(current, bank, scenario, draw):
            day = e['context_dates'][-1]
            if cv.season(day) != held_out:
                continue
            # Match the historical range to the last week used. The issuance stays fixed.
            w = week(e['context_dates'][-1 - lag], held_out)
            bounds = [[v for i, v in reference[s].items() if abs(i - w) <= 2] for s in train]
            level = activity(e, lag)
            if np.isfinite(level) and all(bounds):
                decisions[np.datetime64(day) + 7] = bool(level < min(map(min, bounds)) or level > max(map(max, bounds)))
        yield decisions

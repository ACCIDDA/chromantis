"""Generate matched respiratory pilot studies. The older flu recipes are frozen in round 1."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
parents = json.loads((HERE.parent / 'flu-structure-20261207/round-01.json').read_text())['candidates']
BASE = {'Bq': parents['Bq.smp.ll1.nm10'], 'B': parents['ref.B.nm10'], 'Ar': parents['Ar.peak.nokinsa.nm10']}


def change(recipe, **kw):
    options = dict(item.split('=', 1) for item in recipe.split(','))
    return ','.join(f'{k}={v}' for k, v in (options | kw).items())


def write(name, variants, pairs, description, seeds=range(144, 152), guards=True, save_main=False):
    for suffix in (['', '-early', '-late'] if guards else ['']):
        changes = dict(error_reference='2025-2026') if suffix else (dict(save_samples=1) if save_main else {})
        study = dict(description=description, parents=pairs, seeds=list(seeds),
                     candidates={k: change(v, **changes) for k, v in variants.items()})
        (HERE / f'rp11-{name}{suffix}.json').write_text(json.dumps(study, indent=1) + '\n')


def calendar():
    variants, pairs = {}, {}
    for name, spec in BASE.items():
        for key, kw in {
            'shift': dict(calendar_jitter=35),
            'both': dict(calendar_jitter=35, holiday_append=1),
            'fixed': dict(calendar_jitter=35, holiday_append=1, fixed_holidays=1),
            'exact': dict(holiday_append=1),
            'none': dict(annual_calendar=0),
        }.items():
            variants[f'{name}.{key}'] = change(spec, **kw)
            if key != 'shift':
                pairs[f'{name}.{key}'] = f'{name}.shift'
    write('cal', variants, pairs, 'Flu. Shift the training date up to 35 days, with no holiday columns, shifted holidays or true holidays. Compare with exact date plus holidays and no calendar. Same labels, perturbations and seeds.')
    selected = {k: v for k, v in variants.items() if k.endswith(('.none', '.shift', '.exact'))}
    write('repeat', selected, {k: v for k, v in pairs.items() if k in selected},
          'Fresh flu fits with the same inputs, labels and optimization as the first calendar study. '
          'Compare exact date plus holidays, date shifts of up to 35 days without holiday columns, '
          'and no calendar. Freeze the ED rule from the exploratory study.', seeds=range(160, 176))


def dynamics():
    variants, pairs = {}, {}
    for name in ('Ar', 'Bq'):
        base = change(BASE[name], calendar_jitter=35)
        variants[f'{name}.standard'] = base
        growth = change(base, decoder='growth')
        variants[f'{name}.growth'] = growth
        pairs[f'{name}.growth'] = f'{name}.standard'
        for key, kw in {
            'abrupt': dict(turn_width=.25),
            'gradual': dict(turn_width=1.),
            'supervised': dict(turn_weight=.3),
            'turn': dict(turn_width=.25, turn_weight=.3),
            'smooth': dict(turn_width=1., turn_weight=.3),
        }.items():
            variants[f'{name}.{key}'] = change(growth, **kw)
            pairs[f'{name}.{key}'] = f'{name}.growth'
    write('turn', variants, pairs, 'Flu sampled paths. Factorial comparison of 3 growth rules and 2 supervision weights. '
          'Keep both standard sampled parents. Only the first four future admission labels supervise continuation.', guards=False)


def confirm_turn():
    variants, pairs = {}, {}
    for family in ('Ar', 'Bq'):
        for name, calendar in [('shift', dict(calendar_jitter=35)), ('exact', dict(holiday_append=1)),
                               ('none', dict(annual_calendar=0))]:
            key = f'{family}.{name}'
            base = change(BASE[family], stress_views=0, **calendar)
            variants[key + '.standard'] = base
            variants[key + '.gradual'] = change(base, decoder='growth', turn_width=1.)
            pairs[key + '.gradual'] = key + '.standard'
            if name == 'shift':
                variants[key + '.free'] = change(base, decoder='growth')
                pairs[key + '.free'] = key + '.standard'
    description = ('Flu replication on fresh seeds. Within each calendar and family compare the ordinary sampled '
                   'decoder to a one-week transition between learned slopes, with no extra continuation loss. '
                   'Use the free-growth control with shifted dates to isolate the effect of the transition.')
    # Store trajectories only for the archived replay. Simulated-report checks score weekly quantiles.
    write('turn-repeat', variants, pairs, description, range(184, 200), save_main=True)


def log_paths():
    variants, pairs = {}, {}
    for family in ('Ar', 'Bq'):
        for label, mask in [('usual', {}), ('delay', dict(release_dropout=.5, release_unit='proportion'))]:
            key = f'{family}.{label}'
            base = change(BASE[family], calendar_jitter=35, stress_views=0, save_samples=1, **mask)
            variants[key + '.standard'] = base
            growth = change(base, decoder='growth')
            variants[key + '.levels'] = change(growth, path_basis='levels')
            variants[key + '.increments'] = change(growth, path_basis='increments')
            variants[key + '.free'] = growth
            variants[key + '.gradual'] = change(growth, turn_width=1.)
            pairs[key + '.levels'] = key + '.standard'
            for arm in ('increments', 'free', 'gradual'):
                pairs[f'{key}.{arm}'] = key + '.levels'
            if mask:
                pairs[key + '.standard'] = f'{family}.usual.standard'
    write('log-paths', variants, pairs,
          'Flu. Compare the original sampled weekly model, a log admission level at each lead, weekly '
          'log increments, weekly changes in growth and a gradual change between slopes. The middle three '
          'use identical parameters and forecast the same first week at initialization. Repeat with the '
          'latest ED release hidden for half the training episodes. Finalized labels, simulated reporting, '
          'tree corrections, calendar perturbations, training budgets and evaluation dates match rp11-turn. '
          'Compare both filled and unfilled archives within each family.', range(248, 256), False)


def flu_history():
    variants, pairs = {}, {}
    for rate, options in [('base', {}), ('slow', dict(lr=.00025, epochs=360, patience=40))]:
        base = change(BASE['Bq'], decoder='growth', path_basis='increments', calendar_jitter=35,
                      stress_views=0, **options)
        variants[rate + '.modern'] = base
        for series in ('values', 'matched', 'positivity', 'plus', 'types'):
            name = rate + '.' + series
            variants[name] = change(base, ili_training='pretrain', ili_units='flu_scaled',
                                    ili_path='data/processed/flu-history-2016.npz', ili_series=series, ili_steps=200)
            pairs[name] = rate + '.modern'
    write('flu-history', variants, pairs,
          'Wide sampled flu MLP with weekly log changes, two optimization schedules. Compare modern training '
          'alone to 200 prior updates predicting raw ILI since 2010, matched ILI since 2016, positivity, '
          'ILI times positivity or that product plus separate A and B waves. Only pretraining changes. '
          'All then learn finalized flu admissions and ED from simulated preliminary reports.',
          range(344, 352), guards=False, save_main=True)


def confirm_increments():
    variants, pairs = {}, {}
    for label, options in [
        ('shift', dict(calendar_jitter=35)),
        ('slow', dict(calendar_jitter=35, lr=.00025, epochs=360, patience=40)),
        ('exact', dict(holiday_append=1)),
    ]:
        key = 'Bq.' + label
        base = change(BASE['Bq'], stress_views=0, **options)
        variants[key + '.standard'] = base
        for basis in ('levels', 'increments'):
            variants[key + '.' + basis] = change(base, decoder='growth', path_basis=basis)
            pairs[key + '.' + basis] = key + '.standard'
    write('increments-repeat', variants, pairs,
          'Repeat the wide sampled flu model with original weekly levels, log levels and weekly log changes. '
          'All learn finalized recent and future flu admissions and ED shares from simulated preliminary histories. '
          'Compare each decoder under shifted dates at the original and slower learning rates and under exact '
          'dates with holidays at the original rate. Use equal-size mixtures and the same 16 fresh seeds.',
          range(328, 344), save_main=True)


def confirm_positivity():
    # The modern-only fits are already planned on these same seeds in increments-repeat.
    study = json.loads((HERE / 'rp11-increments-repeat.json').read_text())
    variants = {name.replace('.increments', '.positivity'): change(
                    recipe, save_samples=0, ili_training='pretrain', ili_units='flu_scaled',
                    ili_path='data/processed/flu-history-2016.npz', ili_series='positivity', ili_steps=200)
                for name, recipe in study['candidates'].items() if name.endswith('.increments')}
    write('positivity', variants, {},
          'Pair each fit with the corresponding weekly log change model from increments-repeat on the same '
          'seed, season, calendar and learning schedule. Add 200 updates forecasting clinical flu positivity '
          'from 2016–22 before the identical modern fit. Inputs at evaluation are unchanged.',
          study['seeds'], save_main=True)


def flu_loss():
    variants, pairs = {}, {}
    for family in ('Ar', 'Bq'):
        rate = float(dict(item.split('=') for item in BASE[family].split(','))['lr'])
        for schedule, factor in [('half', .5), ('usual', 1.)]:
            base = change(BASE[family], calendar_jitter=35, lr=rate*factor, epochs=320,
                          patience=35, stress_views=0, save_samples=1)
            for loss, peak, continuation in [('weekly', 0., 0.), ('peak', 1., 0.),
                                             ('continuation', 0., .3), ('both', 1., .3)]:
                key = f'{family}.{schedule}.{loss}'
                recipe = change(base, peak_loss_weight=peak, turn_weight=continuation,
                                weekly_selection=int(peak > 0))
                variants[key + '.standard'] = recipe
                variants[key + '.gradual'] = change(recipe, decoder='growth', turn_width=1.)
                pairs[key + '.gradual'] = key + '.standard'
                if loss != 'weekly':
                    pairs[key + '.standard'] = f'{family}.{schedule}.weekly.standard'
    write('flu-loss', variants, pairs,
          'Train the small and wide sampled flu networks at their original and half learning rates. '
          'Compare a weekly level decoder and a gradual growth transition, each with peak and continuation '
          'supervision switched on or off independently. Use the same weekly validation rule within family, '
          'including log admission loss and any reconstruction weeks. Preserve simulated preliminary inputs, '
          'finalized flu admissions and ED labels, date jitter, recent masks and reporting corrections. '
          'Score weekly forecasts, local maxima, timing and continuation on the archived seasons.',
          range(256, 264), False)


def season():
    variants, pairs = {}, {}
    for name in ('Ar', 'Bq', 'B'):
        # Cross-correcting 24-week contexts in Ar leaves very few eligible pairs.
        for weeks in ((12,) if name == 'Ar' else (12, 24)):
            base = change(BASE[name], calendar_jitter=35, lookback=weeks)
            key = f'{name}.{weeks}'
            variants[key] = base
            if weeks != 12:
                pairs[key] = f'{name}.12'
            for label, size, draw in [('mean', 4, 0), ('draw', 4, 1), ('wide', 8, 1)]:
                if name == 'B' and draw:
                    continue
                variants[f'{key}.{label}'] = change(base, season_code=size, season_draw=draw)
                pairs[f'{key}.{label}'] = key
    write('season', variants, pairs, 'Flu. Infer a shared state from the distribution of encoded histories across states '
          'at each issuance. Compare deterministic vs sampled codes with matched lookback controls.', guards=False)


def trace():
    variants, pairs = {}, {}
    parents = dict(BASE, ArCurve=change(BASE['Ar'], decoder='growth', turn_width=1.))
    for family, recipe in parents.items():
        for length in ([12] if family.startswith('Ar') else [12, 24]):
            key = f'{family}.{length}'
            variants[key] = change(recipe, lookback=length, calendar_jitter=35, stress_views=0)
            for mode in ('average', 'ordered'):
                variants[key + '.' + mode] = change(variants[key], season_trace=mode, season_code=4)
                pairs[key + '.' + mode] = key
    write('trace', variants, pairs, 'At each issuance, feed a small GRU the cross-state distribution of '
          'observations and changes in each week of history. Compare the chronological trace, the same '
          'GRU receiving time-averaged summaries, and the original local model without a GRU. Same raw '
          'history available to the parent encoder in all three cases. Same training date shifts, '
          'simulated preliminary histories, finalized targets and archived replay as rp11-season.',
          seeds=range(200, 208), guards=False)


def confirm_trace():
    variants, pairs = {}, {}
    for family, calendar in [('Ar', dict(calendar_jitter=35)), ('ArExact', dict(holiday_append=1))]:
        key = family + '.12'
        variants[key] = change(BASE['Ar'], lookback=12, stress_views=0, **calendar)
        for mode in ('ordered', 'average'):
            variants[key + '.' + mode] = change(variants[key], season_trace=mode, season_code=4)
            pairs[key + '.' + mode] = key
    for family in ('Bq', 'B'):
        variants[family + '.12'] = change(BASE[family], lookback=12, calendar_jitter=35, stress_views=0)
    write('trace-repeat', variants, pairs,
          'Confirm the small sampled flu network trained on 12 weeks of simulated preliminary histories, '
          'with or without a recurrent summary of state reports in chronological order or averaged over time. '
          'Compare the original shifted dates and separately exact dates plus holidays. Keep finalized flu '
          'admission and ED labels and peak loss fixed. Include shifted wide sampled and quantile references.',
          seeds=range(304, 320))


def excess():
    variants, pairs = {}, {}
    parents = dict(BASE, ArCurve=change(BASE['Ar'], decoder='growth', turn_width=1.))
    for family, recipe in parents.items():
        base = variants[family] = change(recipe, calendar_jitter=35, stress_views=0)
        for weight in (.5, 1.5):
            key = f'{family}.w{weight}'
            variants[key + '.full'] = change(base, extra_log_weight=weight)
            variants[key + '.excess'] = change(variants[key + '.full'], excess_weeks=2)
            pairs[key + '.full'] = pairs[key + '.excess'] = family
    write('excess', variants, pairs, 'Flu. Add a future-only log admission score in training. Compare '
          'the full range with amounts above the mean of available reports over the last two weeks. '
          'Apply the same floor to predictions and outcomes. Keep every task and keep early stopping, '
          'original losses, training inputs and archived replay unchanged within each family.',
          seeds=range(208, 216), guards=False)


def split_history():
    variants, pairs = {}, {}
    for family in ('Bq', 'B'):
        base = change(BASE[family], calendar_jitter=35, stress_views=0)
        variants[family + '.12'] = change(base, lookback=12)
        variants[family + '.24'] = change(base, lookback=24)
        variants[family + '.recent'] = change(base, lookback=24, local_weeks=12)
        pairs[family + '.24'] = pairs[family + '.recent'] = family + '.12'
        for code, size, draw in [('mean', 4, 0), ('wide', 8, 1)]:
            if family == 'B' and draw:
                continue
            key = family + '.' + code
            for view in ('12', '24', 'recent'):
                parent = family + '.' + view
                variants[key + '.' + view] = change(variants[parent], season_code=size, season_draw=draw)
                pairs[key + '.' + view] = parent
            variants[key + '.split'] = change(variants[key + '.recent'], long_season=1)
            pairs[key + '.split'] = key + '.recent'
    write('split', variants, pairs, 'Flu. Give the shared season code 24 weeks while the local forecast '
          'sees only the last 12. Compare against the same network with both windows masked to 12, both '
          'unmasked, and a native 12-week fit. Mask inside the network after training augmentation, '
          'keeping correction and input scaling identical across the three 24-week variants.',
          seeds=range(216, 224), guards=False)


def paths():
    # Same sampled architecture as Ar.standard in rp11-turn, retaining draws for timing and magnitude.
    base = change(BASE['Ar'], calendar_jitter=35, save_samples=1, stress_views=0)
    variants = {'uniform': base, 'near': change(base, tail_share=.2),
                'near_nopeak': change(base, tail_share=.2, peak_loss_weight=0),
                'near_state': change(base, tail_share=.2, season_code=4, season_draw=1)}
    write('path', variants, {'near': 'uniform', 'near_nopeak': 'near', 'near_state': 'near'},
          'Twelve flu weeks from the same path. Compare flat horizon weighting to 80% on weeks 1-4, '
          'and vary peak supervision or shared state. Use rp11-turn Ar.standard for matched four-week scores.',
          guards=False)


def path_shape():
    short, long, short_pairs, pairs = {}, {}, {}, {}
    seeds = range(224, 232)
    for rate, lr in [('base', .002), ('slow', .001)]:
        base = change(BASE['Ar'], calendar_jitter=35, stress_views=0, save_samples=1,
                      lr=lr, epochs=240, patience=35)
        for head, options in [('plain', {}), ('free', dict(decoder='growth')),
                              ('gradual', dict(decoder='growth', turn_width=1.))]:
            key = f'{rate}.{head}'
            short['short.' + key] = change(base, **options)
            long[key] = change(short['short.' + key], tail_share=.2)
            if head != 'plain':
                short_pairs['short.' + key] = 'short.' + rate + '.plain'
                pairs[key] = rate + '.plain'
            for label, loss in [('peak2', dict(peak_loss_weight=2.)), ('energy', dict(path_loss_weight=1.))]:
                long[key + '.' + label] = change(long[key], **loss)
                pairs[key + '.' + label] = key
    design = ('Small sampled flu network with cross-corrected simulated histories, shifted training dates, '
              'final admission and ED outcomes and archived evaluation. Compare ordinary weekly levels, '
              'free growth changes and a gradual switch between slopes at two matched learning rates. ')
    write('short-shape', short, short_pairs, design + 'Four future weeks and their maximum.', seeds, False)
    write('path-shape', long, pairs, design + 'Twelve future weeks with 80% of weekly weight on the first '
          'four. Compare peak supervision, doubled peak supervision and peak plus trajectory energy. '
          'Compare first four weeks to the matched rp11-short-shape fits.', seeds, False)


def peak_windows():
    short, long, pairs = {}, {}, {}
    for rate, lr in [('base', .002), ('slow', .001)]:
        for head, options in [('plain', {}), ('gradual', dict(decoder='growth', turn_width=1.))]:
            key = rate + '.' + head
            recipe = change(BASE['Ar'], calendar_jitter=35, stress_views=0, save_samples=1,
                            lr=lr, epochs=240, patience=35, peak_loss_weight=2., weekly_selection=1, **options)
            short['short.' + key] = recipe
            for label, share in [('all', 0.), ('half', .5), ('first', 1.)]:
                long[key + '.' + label] = change(recipe, tail_share=.2, first_peak_share=share)
                if share:
                    pairs[key + '.' + label] = key + '.all'
    design = ('Small sampled flu network with simulated corrected histories and shifted training dates, '
              'final admissions and ED labels, and archived Wednesday evaluation with gap fills and tree corrections. '
              'Use peak weight two and select epochs on weekly validation only. ')
    seeds = range(320, 328)
    write('short-peaks', short, {'short.' + r + '.gradual': 'short.' + r + '.plain' for r in ('base', 'slow')},
          design + 'Supervise the four-week maximum and its timing.', seeds, False)
    write('path-peaks', long, pairs, design + 'Train for 12 weeks, with 80% of weekly weight on the first four. '
          'Supervise peak size and timing over all twelve weeks, the first four, or both with half weight each.',
          seeds, False)


if __name__ == '__main__':
    calendar()
    dynamics()
    confirm_turn()
    log_paths()
    confirm_increments()
    flu_history()
    confirm_positivity()
    flu_loss()
    season()
    trace()
    confirm_trace()
    excess()
    split_history()
    paths()
    path_shape()
    peak_windows()

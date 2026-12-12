"""Second round specified before the first full matched comparisons."""
import json

from rounds import BASE, HERE, change, write

seeds = range(152, 160)


def sharing():
    study = json.loads((HERE / 'rp11-joint.json').read_text())
    source = study['candidates']
    description = study['description']
    variants, pairs = dict(source), dict(study['parents'])
    for name, recipe in source.items():
        if not name.endswith('.shared'):
            continue
        family = name.split('.')[0]
        for width in (8, 32):
            common = f'{family}.common{3*width}'
            specific = f'{family}.specific{width}'
            variants[common] = change(recipe, adapter_width=3*width)
            variants[specific] = change(recipe, adapter_width=width, pathogen_adapter=1)
            pairs[common] = name
            pairs[specific] = common
    write('joint-adapt', variants, pairs, description +
          ' Add residual updates before decoding, comparing one shared update to three of a third the width, '
          'one per disease. All start at zero. Equal parameter counts within each pair.', seeds, False)

    for label, settings in [('slow', dict(lr=.00025, patience=40, epochs=360)),
                            ('fast', dict(lr=.001, patience=25, epochs=240))]:
        variants = {k: change(v, **settings) for k, v in source.items()}
        write('joint-' + label, variants, study['parents'], description +
              f' Matched learning rate and stopping schedule across every sharing strategy: {settings}.',
              seeds, False)

    variants, pairs = {}, {}
    for name, recipe in source.items():
        for tag, size in [('plain', 0), ('state', 4)]:
            family, arm = name.split('.')
            key = f'{family}-{tag}.{arm}'
            variants[key] = change(recipe, calendar_jitter=35, season_code=size)
            if size:
                pairs[key] = f'{family}-plain.{arm}'
    write('joint-season', variants, pairs, description +
          ' All use 35-day date perturbations in training. Test a four-dimensional season representation '
          'within each sharing strategy, computed from all six histories across states.', seeds, False)


def input_ablation():
    # Separate transfer through shared weights from seeing other trajectories at inference.
    study = json.loads((HERE / 'rp11-joint.json').read_text())
    variants, pairs = {}, {}
    for name, recipe in study['candidates'].items():
        family, arm = name.split('.')
        other = f'{family}-all.{arm}'
        own = f'{family}-own.{arm}'
        variants[other] = recipe
        variants[own] = change(recipe, pathogen_inputs=1)
        pairs[own] = other
    write('joint-inputs', variants, pairs,
          'Retrain the three direct-quantile families from rp11-joint, comparing independent networks, '
          'shared networks and separate output heads. Cross these with using six histories or masking '
          'other pathogens inside the neural model during training and evaluation. The reporting simulator '
          'and correction trees still operate on all six series. Also inspect uncorrected forecasts to '
          'isolate direct access to other diseases at inference. Use the same training seasons, finalized '
          'admission and ED labels, reconstruction loss, archived reports and Hub deadlines as rp11-joint.',
          range(176, 184), False)


def delayed_releases():
    study = json.loads((HERE / 'rp11-joint.json').read_text())
    variants, pairs = {}, {}
    for name, recipe in study['candidates'].items():
        family, arm = name.split('.')
        if arm == 'separate-heads':
            continue
        parent = f'{family}-usual.{arm}'
        variants[parent] = change(recipe, stress_views=0)
        for label, unit in [('ed', 'proportion'), ('hospital', 'count'), ('both', 'all')]:
            key = f'{family}-{label}.{arm}'
            variants[key] = change(variants[parent], release_dropout=.5, release_unit=unit)
            pairs[key] = parent
    write('joint-delay', variants, pairs,
          'Retrain independent and fully shared direct quantile models on all six histories. '
          'For the same half of training episodes in expectation, hide the last ED week, '
          'last admission week or both across all states and diseases. Keep the original '
          'reporting simulation, tree training, finalized labels and early stopping unchanged. '
          'Compare in the standard evaluation and replay the same fits without archive fills.',
          range(232, 240), False)


def empty_histories():
    study = json.loads((HERE / 'rp11-joint.json').read_text())
    variants, pairs = {}, {}
    for name, recipe in study['candidates'].items():
        family, arm = name.split('.')
        if arm == 'separate-heads' or family == 'rsv-Bw':
            continue
        for outage in ('usual', 'outage'):
            mask = dict(release_dropout=.2, release_unit='count', long_outages=1) if outage == 'outage' else {}
            for anchor in ('default', 'scale', 'ed'):
                key = f'{family}-{outage}-{anchor}.{arm}'
                variants[key] = change(recipe, stress_views=0, empty_anchor=anchor, **mask)
                if anchor != 'default':
                    parent = 'scale' if anchor == 'ed' else 'default'
                    pairs[key] = f'{family}-{outage}-{parent}.{arm}'
                elif outage == 'outage':
                    pairs[key] = f'{family}-usual-default.{arm}'
    write('joint-outage', variants, pairs,
          'Retrain shared and independent neighbor MLP and national GRU quantile networks. '
          'If a disease has no admission history at a location, compare the default anchor '
          'with a training-scale fallback or a fallback based on the latest visible ED share. '
          'Cross with withholding all admission histories in 10% of training episodes and '
          'the newest one to six weeks in another 10%. Hold training seasons, simulated reports, '
          'finalized reconstruction and prediction labels and trees fixed as in rp11-joint. '
          'Replay the same fits with and without archive fills.', range(240, 248), False)


def confirm_state():
    study = json.loads((HERE / 'rp11-joint.json').read_text())
    variants, pairs = {}, {}
    for name, recipe in study['candidates'].items():
        family, arm = name.split('.')
        if family != 'covid-T':
            continue
        for calendar, days in [('exact', 0), ('shift', 35)]:
            key = f'{family}-{calendar}'
            plain, state = f'{key}-plain.{arm}', f'{key}-state.{arm}'
            variants[plain] = change(recipe, calendar_jitter=days, stress_views=0)
            variants[state] = change(variants[plain], season_code=4)
            pairs[state] = plain
            if days:
                pairs[plain] = plain.replace('-shift-', '-exact-')
    write('joint-state-repeat', variants, pairs,
          'Confirm a four-number summary of current state histories in the national GRU with direct '
          'quantiles. Compare independently trained networks, a shared network and separate decoders. '
          'For each, cross exact training dates or random shifts up to 35 days with the summary on or off. '
          'Use all six simulated report histories with finalized admissions and ED shares for reconstruction '
          'and future labels. Hold out 2024-25 and 2025-26 in turn from the four seasons starting in 2022. '
          'Replay tree-adjusted Wednesday reports with and without gap filling. Primary comparison is COVID '
          'admissions for independent networks trained with shifted dates.', range(264, 280), False)


def confirm_rsv():
    variants, pairs = {}, {}
    for speed, file in [('slow', 'rp11-joint-slow'), ('base', 'rp11-joint')]:
        source = json.loads((HERE / f'{file}.json').read_text())['candidates']
        for spatial, family in [('neighbors', 'flu-B'), ('national', 'rsv-Bw')]:
            for arm in ('independent', 'shared'):
                for mask in (0, 10):
                    key = f'{speed}-{spatial}-mask{mask}.{arm}'
                    variants[key] = change(source[f'{family}.{arm}'], newest_mask=mask / 100, stress_views=0)
                    if mask:
                        pairs[key] = key.replace('mask10', 'mask0')
                    elif spatial == 'neighbors':
                        pairs[key] = key.replace('neighbors', 'national')
    write('joint-rsv-repeat', variants, pairs,
          'Width 256 direct quantile MLPs with all six histories. Cross independent or shared networks, '
          'neighbor exchange or national context, no masking or 10% per-location newest-week masking in '
          'training, and two learning rates. Hold out 2024-25 and 2025-26 in turn from 2022-23 through '
          '2025-26. Use simulated preliminary histories and finalized admissions and ED shares for the last '
          'and next four weeks. RSV admissions before November 2, 2024 are missing. Evaluate on archived '
          'Wednesday histories with reporting corrections. Test sharing for RSV admissions first in the '
          'neighbor model with masking and learning rate 0.00025.', range(280, 296), False)


def common_design():
    source = json.loads((HERE / 'rp11-joint.json').read_text())['candidates']['flu-B.independent']
    variants, pairs = {}, {}
    for rate, lr in [('slow', .00025), ('base', .0005)]:
        for encoder in ('mlp', 'gru'):
            for area, spatial in [('neighbors', 'neighbors'), ('national', 'national_broadcast')]:
                for shape, decoder in [('quantiles', 'quantile'), ('levels', 'legacy'), ('turn', 'growth')]:
                    for summary in (0, 4):
                        key = f'{rate}-{encoder}-{area}-{shape}.code{summary}'
                        variants[key] = change(source, lr=lr, patience=40, epochs=360, encoder=encoder,
                                               spatial=spatial, decoder=decoder, turn_width=int(shape == 'turn'),
                                               season_code=summary, calendar_jitter=35, stress_views=0)
                        if summary:
                            pairs[key] = key.replace('code4', 'code0')
                        elif shape != 'quantiles':
                            pairs[key] = key.replace(shape, 'levels' if shape == 'turn' else 'quantiles')
    write('joint-design', variants, pairs,
          'Fit a distinct network per disease. All see six simulated preliminary histories, with 10% '
          'newest-week masking per location and 35-day calendar jitter in training. Learn finalized '
          'admissions and emergency visit shares for the previous and next four weeks. Hold out each of '
          '2024-25 and 2025-26 from the four seasons starting in 2022. Mask RSV admissions before '
          'November 2, 2024. Evaluate archived Wednesday inputs with reporting corrections and gap fills. '
          'Cross MLP or GRU, neighbor or national exchange, direct quantiles or sampled levels or sampled '
          'gradual growth transitions, and zero or four pooled season coordinates. Repeat every design '
          'at two learning rates and assess accuracy separately by disease.', range(296, 304), False)
    own = {name: change(recipe, pathogen_inputs=1) for name, recipe in variants.items()}
    write('joint-design-own', own, pairs,
          'Repeat the common design with other diseases hidden from each neural model during training '
          'and evaluation. Keep the six-series reporting simulator and trees. Fit separate networks for '
          'flu, COVID and RSV. Use the same simulated preliminary histories, 10% newest-week masking, '
          '35-day training date shifts, and finalized admission and emergency visit labels as the six-input '
          'fits. Hold out 2024-25 and 2025-26 in turn from 2022-23 through 2025-26. Mask RSV admissions '
          'before November 2, 2024. Compare the same seeds and architectures on archived Wednesday inputs '
          'with gap filling and with or without tree corrections.', range(296, 304), False)


def trajectory():
    for label, factor in [('slow', .5), ('fast', 1.5)]:
        variants, pairs = {}, {}
        for family in ('Ar', 'Bq'):
            recipe = BASE[family]
            lr = float(dict(v.split('=') for v in recipe.split(','))['lr'])
            base = change(recipe, calendar_jitter=35, lr=factor*lr, patience=35, epochs=320,
                          save_samples=1, stress_views=0)
            for model, params in [('standard', {}), ('growth', dict(decoder='growth')),
                                  ('turn', dict(decoder='growth', turn_width=.25, turn_weight=.3)),
                                  ('smooth', dict(decoder='growth', turn_width=1., turn_weight=.3))]:
                key = family + '.' + model
                variants[key] = change(base, **params)
                variants[key + '.state'] = change(variants[key], season_code=4, season_draw=1)
                pairs[key + '.state'] = key
                if model != 'standard':
                    pairs[key] = family + '.standard'
        write('dynamics-' + label, variants, pairs,
              f'Compare sampled weekly, growth and supervised transition decoders at {factor} times the '
              'family learning rate. Cross each with and without sampled season state. Retain paths to '
              'check remaining growth and continuation probability on identical four-week windows.', seeds, False)


if __name__ == '__main__':
    sharing()
    input_ablation()
    delayed_releases()
    empty_histories()
    confirm_state()
    confirm_rsv()
    common_design()
    trajectory()

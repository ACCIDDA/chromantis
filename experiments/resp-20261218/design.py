"""Matched four-week respiratory forecasts for the December 18 refinement."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

HERE = Path(__file__).resolve().parent
DISEASES = ('flu', 'rsv', 'covid')
ROUNDS = ('paths', 'dependence', 'context', 'geography', 'architecture', 'reports')


def reference(disease):
    if disease == 'flu':
        study = json.loads((HERE.parent/'resp-20261216/rp16-flu-pulse.json').read_text())
        return Scenario.from_string(study['candidates']['base.weekly.ed.relative'])
    # December GRUs without extra simulated nationwide outages.
    return Scenario(history_source='artificial', reconstruction_labels=True, error_signals='targets',
                    input_set='target', correction_weeks=2, correction_ed=True, joint_weight=.1,
                    correction_penalty=3., reporting_missingness=False, reporting_method='synchronous_phase_log',
                    reconstruction_weeks=4, ed_transform='logit', turn_width=1., change_weight=2.,
                    weekly_noise=True, encoder='gru', decoder='growth', save_samples=True, width=256,
                    epochs=360, patience=40, pathogen_inputs=True, calendar_jitter=35, fit_partition='pathogen',
                    covariate_encoder='summary', input_normalization='b0', log_loss_weight=.5, newest_mask=.1,
                    spatial='neighbors_us' if disease == 'rsv' else 'national_broadcast',
                    continuations='paths' if disease == 'covid' else 'none')


def variants(group, disease):
    if group == 'paths':
        return dict(signed={}, curvature=dict(curvature_share=.5),
                    energy=dict(path_loss_weight=1., weekly_selection=True),
                    peak=dict(peak_loss_weight=1., weekly_selection=True),
                    both=dict(path_loss_weight=1., peak_loss_weight=1., weekly_selection=True),
                    fortnight=dict(movement_weight=2.), rise=dict(rise_weight=1.),
                    collective=dict(rise_weight=1., collective_share=.5))
    if group == 'dependence' and disease == 'flu':
        # The first eight seeds favored the rise loss for ED and gave opposite
        # admission results by winter for path energy. Repeat both on new seeds.
        return {f'{loss}-{corr}': dict(rise_weight=rise, path_loss_weight=energy,
                                       weekly_selection=bool(energy), learn_rho=learn)
                for loss, rise, energy in [('signed', 0., 0.), ('rise', 1., 0.),
                                           ('energy', 0., 1.), ('rise-energy', 1., 1.)]
                for corr, learn in [('independent', False), ('learned', True)]}
    if group == 'dependence' and disease == 'rsv':
        # Only one winter has admission labels in each fit. Late forecasts after a
        # rise were too low in 2024–25 and too high in 2025–26. Separate reliance
        # on that winter's timing and local scales from weekly error correlation.
        return {f'{dates}-{scale}-{corr}': dict(annual_calendar=calendar,
                calendar_jitter=35 if calendar else 0, input_normalization=scale, learn_rho=learn)
                for dates, calendar in [('calendar', True), ('undated', False)]
                for scale in ('b0', 'none')
                for corr, learn in [('independent', False), ('learned', True)]}
    if group == 'dependence':
        # COVID peak timing favored curvature, while admission WIS in 2025–26
        # favored joint path and peak training. Check both effects on fresh seeds.
        return {f'{loss}-{objective}-{corr}': dict(curvature_share=share,
                path_loss_weight=weight, peak_loss_weight=weight,
                weekly_selection=bool(weight), learn_rho=learn)
                for loss, share in [('signed', 0.), ('curvature', .5)]
                for objective, weight in [('weekly', 0.), ('both', 1.)]
                for corr, learn in [('independent', False), ('learned', True)]}
    if group == 'context' and disease == 'flu':
        # Reversal gains repeated in 2025–26 only. Check whether retrieval adds
        # anything beyond giving the model the same six-week matching features.
        return {f'{loss}-{context}': dict(rise_weight=weight, **options)
                for loss, weight in [('signed', 0.), ('rise', 1.)]
                for context, options in [('local', {}), ('prefix', dict(continuations='prefix')),
                                         ('paths', dict(continuations='paths')),
                                         ('ordered', dict(season_code=4, season_trace='ordered'))]}
    if group == 'context' and disease == 'rsv':
        # With one reporting winter, an RSV admission has no other training
        # winter to retrieve. Separate local count scaling from ED centering
        # and scaling, with and without a recurrent summary across states.
        return {f'{scale}-{summary}': dict(input_normalization=scale, season_code=size, season_trace=trace)
                for scale in ('b0', 'count', 'proportion', 'none')
                for summary, size, trace in [('local', 0, 'none'), ('ordered', 4, 'ordered')]}
    if group == 'context':
        # COVID overpredicted June–September admissions. Separate the seasonal
        # clock, six-week growth features and the retrieved historical changes.
        return {f'{loss}-{context}': dict(annual_calendar=dated, calendar_jitter=35 if dated else 0,
                continuations=history, path_loss_weight=weight, peak_loss_weight=weight,
                weekly_selection=bool(weight))
                for loss, weight in [('signed', 0.), ('both', 1.)]
                for context, dated, history in [('paths', True, 'paths'), ('prefix', True, 'prefix'),
                                                ('calendar', True, 'none'), ('undated', False, 'none')]}
    if group == 'geography' and disease == 'flu':
        # In the forward replay the weekly state summary helped predict reversals.
        # Compare the same encoder with its input averaged over time. Check whether
        # six-week growth features complement the ordered sequence.
        return {f'{loss}-{context}': dict(rise_weight=weight, season_code=size,
                season_trace=trace, continuations=features)
                for loss, weight in [('signed', 0.), ('rise', 1.)]
                for context, size, trace, features in [('neighbors', 0, 'none', 'none'),
                                                       ('average', 4, 'average', 'none'),
                                                       ('ordered', 4, 'ordered', 'none'),
                                                       ('ordered-prefix', 4, 'ordered', 'prefix')]}
    if group == 'geography' and disease == 'rsv':
        # Per-location normalization improved admission WIS in 2024–25 and
        # hurt it in 2025–26. Test whether either effect requires passing
        # the national or neighboring states' histories between locations.
        return {f'{scale}-{space}': dict(input_normalization=scale, spatial=space)
                for scale in ('b0', 'none')
                for space in ('none', 'neighbors', 'national_broadcast', 'neighbors_us')}
    if group == 'geography':
        # COVID admission WIS favored the six-week summary alone over
        # retrieval in 2025–26. Repeat on fresh seeds and test if passing the
        # US history contributes to summer overprediction. Both summaries
        # still include growth among the four nearest states.
        return {f'{loss}-{history}-{space}': dict(spatial=space, continuations=history,
                path_loss_weight=weight, peak_loss_weight=weight, weekly_selection=bool(weight))
                for loss, weight in [('signed', 0.), ('both', 1.)]
                for history in ('paths', 'prefix')
                for space in ('national_broadcast', 'none')}
    if group == 'architecture' and disease == 'flu':
        # The signed-change MLP with ordered state histories improved
        # forward WIS in the geography round. Repeat against neighbors alone
        # and check whether the effect depends on model width or encoder.
        return {f'{encoder}-{width}-{context}': dict(encoder=encoder, width=width,
                season_code=size, season_trace=trace)
                for encoder in ('mlp', 'gru') for width in (128, 256)
                for context, size, trace in [('neighbors', 0, 'none'), ('ordered', 4, 'ordered')]}
    if group == 'architecture' and disease == 'rsv':
        # At both rates, averaging weekly admission quantiles with the
        # reference helped in both seasons for the normalized neighbors GRU.
        # Repeat and vary the encoder, path basis and national signal.
        return {f'{encoder}-{basis}-{space}': dict(encoder=encoder, path_basis=basis,
                turn_width=turn, spatial=space)
                for encoder in ('mlp', 'gru') for basis, turn in [('levels', 0.), ('acceleration', 1.)]
                for space in ('neighbors', 'neighbors_us')}
    if group == 'architecture':
        # National histories helped COVID in both seasons. The six-week
        # summary and path/peak losses improved forward admissions twice,
        # but summer overprediction persisted. Compare direct level offsets
        # with the switch between two growth rates, holding those gains fixed.
        return {f'{encoder}-{arm}': dict(encoder=encoder, continuations=history,
                path_loss_weight=weight, peak_loss_weight=weight, weekly_selection=bool(weight),
                turn_width=0. if levels else 1., path_basis='levels' if levels else 'acceleration')
                for encoder in ('mlp', 'gru')
                for arm, history, weight, levels in [('paths', 'paths', 0., False),
                                                     ('prefix', 'prefix', 0., False),
                                                     ('prefix-both', 'prefix', 1., False),
                                                     ('prefix-both-levels', 'prefix', 1., True)]}
    if group == 'reports' and disease == 'flu':
        # With the same holiday MLP, repeat week 0 shifts on fresh seeds.
        # Check how much they depend on hiding the latest ED report in
        # half of the training examples. Evaluation inputs remain fixed.
        return {f'mlp-{width}-{context}-delay{delay}': dict(width=width, ed_delay=delay,
                season_code=size, season_trace=trace)
                for width in (128, 256)
                for context, size, trace in [('neighbors', 0, 'none'), ('ordered', 4, 'ordered')]
                for delay in (0., .5)}
    if group == 'reports' and disease == 'rsv':
        # The 50/50 blend with a neighbors GRU helped RSV admissions at
        # week 0, but later weeks still favored the fixed ensemble. Vary
        # simulated reporting errors and ED delays with and without US input.
        return {f'{space}-strength{strength}-delay{delay}': dict(spatial=space,
                reporting_strength=strength, ed_delay=delay)
                for space in ('neighbors', 'neighbors_us')
                for strength in (.5, 1.) for delay in (0., .5)}
    if group == 'reports':
        # Week 0 shifts helped forward COVID admissions but still overshot
        # the retrospective summer. Repeat on fresh seeds while varying
        # the reporting errors applied to training histories.
        return {f'{encoder}-{arm}': dict(encoder=encoder, continuations=history,
                path_loss_weight=weight, peak_loss_weight=weight, weekly_selection=bool(weight),
                reporting_strength=strength, ed_delay=delay)
                for encoder in ('mlp', 'gru')
                for arm, history, weight, strength, delay in [('paths', 'paths', 0., 1., 0.),
                    ('prefix-both', 'prefix', 1., 1., 0.), ('smaller-errors', 'prefix', 1., .5, 0.),
                    ('ed-delay', 'prefix', 1., 1., .5)]}
    raise ValueError(group)


def study(name):
    prefix, disease, group = name.split('-')
    assert prefix == 'rp18' and disease in DISEASES
    problem = Problem.load(f'problems/us-{disease}-short-term-coverage.json')
    base = reference(disease)
    start = 720 + 8 * ROUNDS.index(group)
    candidates, parents = {}, {}
    for rate, lr in [('base', .0005), ('slow', .00025)]:
        parent = None
        for arm, options in variants(group, disease).items():
            model = replace(base, lr=lr, **options)
            problem.validate_scenario(model)
            key = f'{rate}.{arm}'
            candidates[key] = model.scenario_string
            if model == replace(base, lr=lr):
                parent = key
        assert parent
        parents.update({k: parent for k in candidates if k.startswith(rate+'.') and k != parent})
    assert len(set(candidates.values())) == len(candidates) == 16
    return dict(description=f'{disease} four-week sampled paths, {group}. Train on 2022–23 through 2025–26 '
                'excluding the evaluation season. Primary 2025–26 forward comparison, retrospective 2024–25 '
                'sensitivity using later training data. Simulated preliminary admissions and ED inputs, '
                'revised labels for four recent and four future weeks, reported Wednesday T−0 evaluation '
                'with revised fills. RSV admission labels begin November 2, 2024. Compare matched seeds and '
                'rates within each season. No 2026–27 evaluation.', candidates=candidates,
                parents=parents, seeds=list(range(start, start+8)))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        for group in ROUNDS:
            for disease in DISEASES:
                print(f'rp18-{disease}-{group}')
    else:
        print(json.dumps(study(sys.argv[1]), indent=2))

"""Paired season diversity and late-horizon objectives in the December respiratory models."""
from dataclasses import replace
import json
from pathlib import Path

from chromantis.model.scenario import Scenario
from chromantis.problem import Problem

HERE = Path(__file__).parent
LIVE = HERE.parent / 'live-20261216'


def live(study, name):
    return Scenario.from_string(json.loads((LIVE / study).read_text())['candidates'][name])


def build(key, problem, models, *, cross=False):
    p = Problem.load(f'problems/{problem}.json')
    candidates, parents = {}, {}
    mixes = [('equal', 0., 0.), ('seasons', .75, 0.), ('later', 0., .70), ('both', .75, .70)]
    if cross:
        mixes = mixes[:1]
    for architecture, model in models.items():
        for rate, lr in [('base', .0005), ('slow', .00025)]:
            base = f'{architecture}.{rate}'
            for mix, bag, far in mixes:
                s = replace(model, lr=lr, season_bag=bag, far_share=far)
                p.validate_scenario(s)
                name = f'{base}.{mix}'
                candidates[name] = s.scenario_string
                if mix != 'equal':
                    parents[name] = f'{base}.equal'
    assert len(candidates) == len(set(candidates.values()))
    study = dict(description='Train on three of the 2022–23 through 2025–26 seasons, holding out 2024–25 and 2025–26 in turn. Simulated preliminary histories, revised four recent and four future weeks of admissions and ED labels. Vary season weights and weight on forecast horizons 2–3 in training only. Unchanged validation, reporting corrections and scoring.',
                 parents=parents, seeds=list(range(416, 424)), candidates=candidates)
    if cross:
        study['description'] = (
            'Complete the spatial context by season summary comparison with rp16-joint equal weights. '
            'Add national context with a four-dimensional summary and neighbors without a summary. '
            'Separate disease GRUs, both growth and direct quantiles, paired seeds and rates. '
            'Hold out 2024–25 and 2025–26 in turn, train on the other three seasons of 2022–23 '
            'through 2025–26 using simulated preliminary reports and revised past four and future '
            'four weeks of admission and ED labels. Evaluate Wednesday reports with and without gap fills.')
        joint = json.loads((HERE / 'rp16-joint.json').read_text())
        assert joint['seeds'] == study['seeds']
        assert not set(candidates.values()).intersection(joint['candidates'].values())
    path = HERE / f'rp16-{key}.json'
    path.write_text(json.dumps(study, indent=2) + '\n')
    print(path, len(candidates), len(candidates) * len(study['seeds']))


def covid_paths(national):
    p = Problem.load('problems/us-covid-short-term-coverage.json')
    candidates, parents = {}, {}
    # This is a two-channel COVID-only panel, so the no-feature comparison is fitted again.
    for decoder in ('growth','quantile'):
        for rate,lr in [('base',.0005),('slow',.00025)]:
            base = f'{decoder}.{rate}'
            for mode in ('none','prefix','paths'):
                model = replace(national, decoder=decoder, turn_width=float(decoder=='growth'),
                                lr=lr, continuations=mode)
                p.validate_scenario(model)
                name = f'{base}.{mode}'
                candidates[name] = model.scenario_string
                if mode!='none':
                    parents[name] = f'{base}.none'
    assert len(set(candidates.values())) == len(candidates)
    study = dict(description=(
        'COVID-only national GRU fitted on three of 2022–23 to 2025–26 with 2024–25 and 2025–26 '
        'held out in turn. Simulated preliminary inputs, revised recent and future four weeks of '
        'admissions and ED labels. Compare no additions with six-week local and neighbor summaries '
        'and with those summaries plus mean and spread of four-week changes from 128 matched '
        'historical prefixes. Match within the training split and exclude the query seasons during '
        'optimization and epoch selection. Evaluate Wednesday inputs with and without gap fills.'),
        candidates=candidates,parents=parents,seeds=list(range(424,432)))
    (HERE/'rp16-covid-paths.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_outages(national):
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for decoder,mode in [('growth','paths'),('growth','none'),('quantile','paths')]:
            model = replace(national,decoder=decoder,turn_width=float(decoder=='growth'),lr=lr,
                            continuations=mode,save_samples=decoder=='growth')
            base = f'{decoder}.{rate}.{mode}'
            conditions = [('unchanged',0.,False),('outage08',.08,True),('outage25',.25,True)]
            if decoder=='growth' and mode=='paths':
                conditions.append(('oneweek25',.25,False))
            for label,probability,long in conditions:
                variant = replace(model,release_dropout=probability,long_outages=long)
                problem.validate_scenario(variant)
                name = f'{base}.{label}'
                candidates[name] = variant.scenario_string
                if probability:
                    parents[name] = base+'.unchanged'
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'Fresh paired COVID national GRUs. Train on three of 2022–23 through 2025–26 and hold out '
        '2024–25 and 2025–26 in turn. Use simulated preliminary reports and revised admissions and ED '
        'labels for the recent and future four weeks. Withhold both signals across all locations in '
        '8% or 25% of training episodes. Hide the full 12 weeks half the time and one to six latest '
        'weeks otherwise. Compare unchanged training and a newest-week-only outage. Keep the usual '
        'independent 10% state mask throughout. Compare sampled growth with and without historical '
        'matches and direct quantiles with matches. Replay Wednesday inputs with and without gap fills.'),
        candidates=candidates,parents=parents,seeds=list(range(448,456)))
    (HERE/'rp16-covid-outages.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_turns(national):
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    candidates, parents = {}, {}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        model = replace(national,lr=lr,continuations='paths',save_samples=True)
        for label,weight in [('usual',None),('noise',0.),('light',.5),('changes',2.)]:
            shared = replace(model,weekly_noise=weight is not None,change_weight=weight or 0.)
            variants = {'paths':shared}
            if label in ('usual','changes'):
                variants.update(none=replace(shared,continuations='none'),
                                gaps=replace(shared,release_dropout=.08,long_outages=True))
            if label=='usual':
                variants['direct'] = replace(shared,decoder='quantile',turn_width=0.,save_samples=False)
            if label=='changes':
                variants['ed'] = replace(shared,ed_delay=.5)
            for mode,variant in variants.items():
                problem.validate_scenario(variant)
                prefix = 'quantile' if mode=='direct' else 'growth'
                name = f'{prefix}.{rate}.{mode}.{label}'
                candidates[name] = variant.scenario_string
                if mode=='ed':
                    parents[name] = f'growth.{rate}.paths.changes'
                elif label!='usual':
                    parents[name] = f'growth.{rate}.{mode}.usual'
                elif mode=='gaps':
                    parents[name] = f'growth.{rate}.paths.usual'
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'National COVID GRUs with eight fresh paired seeds. Train on three of 2022–23 through '
        '2025–26, holding out 2024–25 and 2025–26 in turn. Use simulated preliminary inputs and '
        'revised admissions and ED labels for the recent and future four weeks. Replay archived '
        'Wednesday inputs with and without gap fills. Primary comparison at learning rate 0.0005 '
        'with 128 matched historical continuations adds independent weekly deviations and weight 2 '
        'on signed changes to gradual growth. Check peak timing and reversal Brier scores on issues '
        'with current admission reports alongside weekly WIS, peak size and totals. Check the same '
        'contrast without matches and with nationwide gaps in 8% of training episodes. Separately '
        'test weaker change losses, an extra week of ED delay in half of episodes and direct quantiles.'),
        candidates=candidates,parents=parents,seeds=list(range(488,496)))
    (HERE/'rp16-covid-turns.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_movement():
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-covid-turns.json').read_text())
    # The asinh change score on archived pilot draws was 3–6 times the
    # pair score. Center its search at one fifth the paired loss weight.
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for name,noise,pairs,move in [
                ('usual',False,0.,0.),('noise',True,0.,0.),
                ('pairs_light',True,.5,0.),('changes',True,2.,0.),('pairs_heavy',True,8.,0.),
                ('move_light',True,0.,.1),('move',True,0.,.4),('move_heavy',True,0.,1.6),
                ('split',True,1.,.2),('both',True,2.,.4)]:
            base = Scenario.from_string(prior['candidates'][f'growth.{rate}.paths.usual'])
            model = replace(base,weekly_noise=noise,change_weight=pairs,movement_weight=move)
            problem.validate_scenario(model)
            key = rate+'.'+name
            candidates[key] = model.scenario_string
            if name!='usual':
                parent = 'usual' if name=='noise' else 'noise' if not move else 'changes'
                parents[key] = rate+'.'+parent
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'National COVID growth GRU with training-season continuations. Fit the other three seasons '
        'of 2022–23 through 2025–26 holding out 2024–25 and 2025–26 separately. Simulated preliminary '
        'reports and revised recent and future four weeks of admissions and ED labels. Evaluate the '
        'same fits on archived Wednesday reports and with gaps filled. Primary comparison averages '
        'both learning rates on archived issues with current admissions. Compare weekly deviations '
        'and weight 0.4 on the change in two-week means to identical deviations and weight 2 on '
        'all six signed weekly changes. Score direction after a rise and WIS of the change in means '
        'with weekly quantiles fixed. Check peak timing, reversals, weekly WIS and peak size. Vary '
        'both loss weights fourfold each way and try both together. Keep weekly epoch selection.'),
        candidates=candidates,parents=parents,seeds=list(range(528,536)))
    (HERE/'rp16-covid-movement.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_synchrony():
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-flu-gap-confirm.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for arm in ('ed','both'):
            prefix = f'{rate}.weekly.{arm}'
            base = Scenario.from_string(prior['candidates'][prefix])
            for label,w,share in [('baseline',0.,0.),('local',2.,0.),('collective',2.,1.),
                                  ('light',.5,.5),('mixed',2.,.5),('heavy',8.,.5)]:
                model = replace(base,rise_weight=w,collective_share=share)
                problem.validate_scenario(model)
                key = f'{prefix}.{label}'
                candidates[key] = model.scenario_string
                if w:
                    parents[key] = prefix+'.baseline'
    assert len(set(candidates.values()))==24
    study = dict(description=(
        'Flu holiday MLP with weekly deviations and weight 2 on signed changes. Hold out 2024–25 '
        'and 2025–26 separately from 2022–23 through 2025–26. Use simulated preliminary histories, '
        'mask the newest ED week half the time and separately add nationwide reporting gaps. '
        'Keep revised admission and ED labels for four recent and four future weeks. Use visible '
        'four-week rises only for the additional loss. Score decline and continuation at the old '
        'pace by state, across states within a member, or equally on both. Below ten eligible states '
        'use the local score. Keep weekly validation. Primary contrast averages both learning rates '
        'on archived Wednesdays, equal split at weight 2 versus unchanged. Evaluate the distribution '
        'of the fraction reversing after a rise and the state direction score for admissions. '
        'Check ED, peak timing and size, native and blended weekly WIS, and the same fits with '
        'gaps filled. Keep the baseline weekly blend fixed separately to isolate path ordering.'),
        candidates=candidates,parents=parents,seeds=list(range(544,552)))
    (HERE/'rp16-flu-synchrony.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_forward():
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-flu-gap-confirm.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for arm in ('usual','ed','both','rare'):
            name = rate+'.weekly.'+arm
            model = replace(Scenario.from_string(prior['candidates'][name]),
                            correction_ed=False,training_window='recent2')
            problem.validate_scenario(model)
            candidates[name] = model.scenario_string
            if arm!='usual':
                parents[name] = prior['parents'][name]
    assert len(set(candidates.values()))==8
    study = dict(description=(
        'Chronological by season. Fit flu holiday MLPs with weekly deviations and signed change loss '
        'on 2022–23 and 2023–24 for 2024–25, then 2023–24 and 2024–25 for 2025–26. Simulate '
        'preliminary histories and learn revised recent and future four weeks of admissions and ED. '
        'The 2023–24 report archive has only five eligible joint windows and zero for inner selection. '
        'Exclude ED vintages issued before August 2024 only from the reporting process, retaining '
        'revised ED histories and labels. Learn admission corrections only. Compare no extra delay, '
        'one extra ED delay in half of training examples, then also 25% or 8% common outages. '
        'Use both learning rates and the same eight seeds as rp16-flu-gap-confirm. Compare raw and '
        'corrected archived inputs and separately score the same fits with revised fills. Check '
        'the January adjustment against unchanged native draws for the ED-delay network with 8% '
        'common gaps, averaging rates on archived inputs with admission corrections. Keep the '
        'other three networks and no correction as sensitivity checks. The comparison with the '
        'three-season fits changes both training years and the reporting process.'),
        candidates=candidates,parents=parents,seeds=prior['seeds'])
    (HERE/'rp16-flu-forward.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_release():
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-flu-gap-confirm.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        prefix = rate+'.weekly.'
        models = {arm:Scenario.from_string(prior['candidates'][prefix+arm])
                  for arm in ('ed','both','rare','donor_ed')}
        donor = models['donor_ed']
        models.update(donor_light=replace(donor,ed_delay=.25),donor_heavy=replace(donor,ed_delay=.75),
                      donor_rare=replace(models['rare'],reporting_missingness=True))
        for arm,model in models.items():
            problem.validate_scenario(model)
            candidates[prefix+arm] = model.scenario_string
            if arm!='ed':
                parents[prefix+arm] = prefix+dict(both='ed',rare='both',donor_ed='ed').get(arm,'donor_ed')
    assert len(set(candidates.values()))==14
    study = dict(description=(
        'Flu holiday growth MLP with sampled weekly variation and signed change loss 2. Train on the '
        'other three seasons of 2022–23 through 2025–26, holding out 2024–25 and 2025–26 separately. '
        'Simulate preliminary reports and learn revised recent and future four weeks of admissions '
        'and ED. Hide the newest ED week in half the examples. Compare an additional 25% or 8% common '
        'outage, archived training donor masks, both donor masks and 8% outages, and 25% or 75% ED '
        'delay with donor masks. Primary comparison averages both rates on archived Wednesday inputs. '
        'Keep equal B7 and holiday admissions when current. For late admissions use 75% of the 8% '
        'outage network plus 25% trees. For ED-only gaps use half donor-mask network and half trees. '
        'Compare against half trees and half 25% outage network for either gap. For ED use half trees '
        'and half donor-mask network, replacing half the network weight with B7 when ED is late, versus '
        'half trees and a quarter each B7 and ED-delay network. Hold the latter network trajectory ranks '
        'fixed. Check current-week WIS, rise direction, peak week and size, reversals, and revised fills. '
        'Fresh seeds check stability on previously examined epidemics.'),
        candidates=candidates,parents=parents,seeds=list(range(568,576)))
    (HERE/'rp16-flu-release.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_refit():
    problem = Problem.load('problems/us-flu-production-coverage.json')
    prior = json.loads((HERE/'rp16-flu-release.json').read_text())
    candidates = {k:v for k,v in prior['candidates'].items() if not k.endswith(('donor_light','donor_heavy'))}
    assert len(set(candidates.values()))==10
    for scenario in candidates.values():
        model = Scenario.from_string(scenario)
        problem.validate_scenario(model)
        assert model.lookback==12 and model.reconstruction_labels and model.save_samples
    study = dict(description=(
        'Research replay only. Train flu holiday growth networks at two learning rates on '
        '2022–23 through 2025–26. Simulate preliminary inputs, hide the newest ED week half '
        'the time and learn revised admissions and ED for four recent and four future weeks. '
        'Compare no further masking, common outages at 25% and 8%, archived donor masks and '
        'donor masks with 8% outages. Replay archived Wednesdays October 14 to December 9, '
        '2026 against outcomes through December 12. Use the ED-delay network for path ranks '
        'with trend smoothing. When both reports are current, use equal B7 and holiday '
        'admission quantiles. When only ED is late use half trees and half donor network. '
        'When admissions are late use one quarter trees and three quarters 8% outage network. '
        'For ED use half trees and half donor network, replacing half the network weight '
        'with B7 when ED is late. Check lifting low admission quantiles during widespread '
        'rises, widening both tails and using a single network for both kinds of delay. '
        'Compare pure trees and equal pools of complete donor and 8% outage trajectories. '
        'These weeks informed selection.'),
        candidates=candidates,parents={k:v for k,v in prior['parents'].items() if k in candidates},
        seeds=list(range(584,592)))
    (HERE/'rp16-flu-refit.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_pulse():
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-flu-gap-confirm.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for arm in ('ed','both'):
            prefix = f'{rate}.weekly.{arm}'
            base = Scenario.from_string(prior['candidates'][prefix])
            for label,gain,relative in [('baseline',0.,False),('absolute',4.,False),('light',1.,True),
                                        ('relative',4.,True),('strong',16.,True)]:
                model = replace(base,holiday_gain=gain,holiday_relative=relative)
                problem.validate_scenario(model)
                key = f'{prefix}.{label}'
                candidates[key] = model.scenario_string
                if gain:
                    parents[key] = prefix+'.baseline'
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'Flu holiday MLP with weekly variation, signed changes weight 2 and simulated preliminary '
        'reports. Hide the latest ED week in half the training examples, with or without nationwide '
        'gaps. Use revised admissions and ED for four recent and four future weeks. Hold out 2024–25 '
        'and 2025–26 separately from 2022–23 through 2025–26. Learn two offsets per target for the '
        'week containing Christmas and the next week. Primary contrast subtracts the offset for '
        'the last available report, gain 4 versus the same fits without offsets. Test gain 1 and '
        '16 and no subtraction. Compare Christmas and New Year WIS in each season averaged over '
        'both rates and both masking schemes, then peak timing, reversals and direction on the '
        'five affected forecasts. Check January and full-season harm. Replay archived Wednesday '
        'inputs with gaps and with revised fills. The two test holidays informed this experiment.'),
        candidates=candidates,parents=parents,seeds=list(range(560,568)))
    (HERE/'rp16-flu-pulse.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_winter():
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    for window,source in [('forward','forward'),('confirm','gap-confirm')]:
        prior = json.loads((HERE/f'rp16-flu-{source}.json').read_text())
        candidates,parents = {},{}
        for rate in ('base','slow'):
            for arm in (['ed','both','rare'] if window=='forward' else ['ed','both','rare','donor_ed']):
                prefix = f'{rate}.weekly.{arm}'
                base = Scenario.from_string(prior['candidates'][prefix])
                for label,gain in [('baseline',0.),('relative',4.)]:
                    model = replace(base,holiday_gain=gain,holiday_relative=bool(gain))
                    problem.validate_scenario(model)
                    key = f'{prefix}.{label}'
                    candidates[key] = model.scenario_string
                    if gain:
                        parents[key] = prefix+'.baseline'
        assert len(set(candidates.values()))==(12 if window=='forward' else 16)
        training = ('Train on 2022–23 and 2023–24 for 2024–25, then 2023–24 and 2024–25 for '
                    '2025–26. Omit ED vintages before August 2024 from reporting simulation, '
                    'retain revised ED histories and labels, and correct admissions only. '
                    if window=='forward' else
                    'Hold out 2024–25 and 2025–26 separately and train on the other three seasons '
                    'of 2022–23 through 2025–26. Correct both admissions and ED. Also try the '
                    'reporting masks from training-season donors together with extra ED delay. ')
        study = dict(description=training+(
            'Fit flu holiday MLPs with weekly variation and signed change loss 2 to simulated '
            'preliminary histories and revised recent and future four weeks of admissions and ED. '
            'Hide the latest ED week in half of training examples. Compare no extra gaps with '
            'nationwide gaps in 25% or 8% of examples. Primary comparison averages scores over '
            'both rates and the original 0% and 25% gaps. Learn a Christmas and following-week '
            'offset relative to the latest visible report, gain 4, versus no offsets. Check '
            'holiday WIS, complete-path peak timing and size, reversals and full-season WIS on '
            'archived Wednesdays. Repeat with revised fills. Separately test the January adjustment '
            'based on the last pre-Christmas ED week versus 2023. Use paths from 8% gap training '
            'throughout that check. The same two evaluation seasons motivated these choices.'),
            candidates=candidates,parents=parents,seeds=list(range(632,640)))
        (HERE/f'rp16-flu-winter-{window}.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_amplitude():
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-covid-turns.json').read_text())
    candidates, parents = {}, {}
    for rate in ('base','slow'):
        for loss in ('usual','changes'):
            prefix = f'growth.{rate}.paths.{loss}'
            base = Scenario.from_string(prior['candidates'][prefix])
            for mode in ('none','admissions','ed','joint','independent'):
                name = prefix+'.'+mode
                model = replace(base,wave_scale=mode)
                problem.validate_scenario(model)
                candidates[name] = model.scenario_string
                if mode!='none':
                    parents[name] = prefix+'.none'
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'COVID national GRUs predicting complete four-week paths with 128 training continuations. '
        'Train on the other three seasons of 2022–23 through 2025–26 holding out 2024–25 and '
        '2025–26 separately. Randomly multiply uncorrected simulated preliminary histories '
        'by 1, 1/2 or 1/4. One factor per training episode across all states and weeks. Undo that '
        'factor on predictions before comparing with unchanged revised recent and future four weeks '
        'of admissions and ED labels. Leave validation and retrieval library unscaled. Evaluate unscaled reports with the existing two-week correction. '
        'Primary contrast uses admissions only versus unchanged with weekly variation and signed '
        'change loss 2, averaging the scores at both rates. Check ED only, common or independent '
        'factors and smooth growth. Score archived current admissions, summer and visible rises '
        'against fixed neural and scaled tree blends. Replay gaps filled separately.'),
        candidates=candidates,parents=parents,seeds=list(range(536,544)))
    (HERE/'rp16-covid-amplitude.json').write_text(json.dumps(study,indent=2)+'\n')


def holiday_candidates(problem,prior,prefixes):
    candidates,parents = {},{}
    for prefix in prefixes:
        base = Scenario.from_string(prior['candidates'][prefix])
        assert base.save_samples and base.reconstruction_labels
        for label,gain,relative in [('baseline',0.,False),('absolute',4.,False),('light',1.,True),
                                    ('relative',4.,True),('strong',16.,True)]:
            model = replace(base,holiday_gain=gain,holiday_relative=relative)
            problem.validate_scenario(model)
            key = f'{prefix}.{label}'
            candidates[key] = model.scenario_string
            if gain:
                parents[key] = prefix+'.baseline'
    assert len(set(candidates.values()))==20
    return candidates,parents


def covid_pulse():
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-covid-amplitude.json').read_text())
    prefixes = [f'growth.{rate}.paths.changes.{scale}' for rate in ('base','slow') for scale in ('none','admissions')]
    candidates,parents = holiday_candidates(problem,prior,prefixes)
    study = dict(description=(
        'Fit national COVID GRUs with historical continuations, weekly variation and signed '
        'change loss 2 on three of 2022–23 through 2025–26. Hold out 2024–25 and 2025–26 in '
        'turn. Simulate preliminary reports and learn revised recent and future four weeks of '
        'admissions and ED shares. Compare unscaled training with multiplying admission inputs '
        'by 1, 1/2 or 1/4 and reversing that factor on predictions before scoring. Learn offsets '
        'for Christmas week and the following week. Primary contrast uses gain 4 and subtracts '
        'the effect at the last visible report, against matched training without offsets. '
        'Average paired scores over both learning rates and both scaling schemes. Also check '
        'gains 1 and 16, no subtraction, and fixed offsets from the 2022 and 2023 COVID series '
        'applied after forecasting. Use archived Wednesdays with and without revised gap fills. '
        'Score the nine issues centered on Christmas, whole-path peak week and size, reversals, '
        'current-week accuracy and harm outside winter. These winters informed the choice.'),
        candidates=candidates,parents=parents,seeds=list(range(600,608)))
    (HERE/'rp16-covid-pulse.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_refit():
    problem = Problem.load('problems/us-covid-production-coverage.json')
    prior = json.loads((HERE/'rp16-covid-amplitude.json').read_text())
    candidates = {k:v for k,v in prior['candidates'].items() if k.endswith(('.none','.admissions'))}
    assert len(set(candidates.values()))==8
    for scenario in candidates.values():
        model = Scenario.from_string(scenario)
        problem.validate_scenario(model)
        assert model.lookback==12 and model.reconstruction_labels and model.save_samples
    study = dict(description=(
        'Research replay only. Fit national COVID growth GRUs with historical continuations '
        'on 2022–23 through 2025–26. Use simulated preliminary reports and revised recent and '
        'future four-week admissions and ED labels. Compare smooth growth with weekly variation '
        'and signed change loss at two learning rates. Separately scale admission inputs by 1, '
        '1/2 or 1/4 and undo scaling on training predictions. Replay frozen 2026 Wednesday '
        'reports, replacing November 11 by November 12 only as a sensitivity check. Use six '
        'matched filings, November 4 to December 9, with outcomes through December 12. '
        'Primary path template uses weekly variation and change loss without scaling, reporting '
        'both rates. Compare native paths to 75% fixed neural and 25% scaled tree admission '
        'quantiles when current, scaled outage trees otherwise. Use staged ED weights. Check '
        '50% trees, additional ED weight during delayed rises and a pure tree benchmark. '
        'Keep original joint path ranks as primary. Check within-pair ED deviations with and '
        'without admission slope variation. These weeks informed selection.'),
        candidates=candidates,parents={k:v for k,v in prior['parents'].items() if k in candidates},
        seeds=list(range(576,584)))
    (HERE/'rp16-covid-refit.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_extended():
    problem = Problem.load('problems/us-covid-12week-coverage.json')
    short = json.loads((HERE/'rp16-covid-turns.json').read_text())
    candidates, parents = {}, {}
    for rate in ('base','slow'):
        for label in ('usual','changes'):
            prefix = f'growth.{rate}.paths.{label}'
            model = Scenario.from_string(short['candidates'][prefix])
            for window,share in [('weekly',None),('twelve',0.),('joint',.5),('four',1.)]:
                variant = replace(model,tail_share=.2,peak_loss_weight=0. if share is None else 2.,
                                  weekly_selection=share is not None,first_peak_share=share or 0.)
                problem.validate_scenario(variant)
                name = f'{prefix}.{window}'
                candidates[name] = variant.scenario_string
                if share is not None:
                    parents[name] = f'{prefix}.weekly'
    assert len(set(candidates.values()))==16
    study = dict(description=(
        'Can a twelve-week COVID path issued before reports stop cover a prolonged gap? Fit national '
        'growth GRUs on three of 2022–23 through 2025–26, excluding 2024–25 and 2025–26 in turn. '
        'Use simulated preliminary inputs and 128 matched training continuations. Learn revised '
        'admissions and ED for four recent and twelve future weeks. Reserve 20% of future weekly loss '
        'for weeks 5–12. Use the same seeds, rates and weekly deviations with change loss or ordinary '
        'growth as the four-week rp16-covid-turns fits. Compare no peak loss with weight 2 on '
        'admission peak size and timing over four weeks, twelve weeks or both equally. Select epochs '
        'on weekly validation loss. Primary comparison uses joint peak losses, change loss and rate '
        '0.0005 versus the paired four-week model extended using training blocks. Shift complete '
        'paths by one, three and six weeks on matched archived issues and by the observed delay on '
        'actual interruptions. Check ordinary first-four-week WIS and both peak windows separately.'),
        candidates=candidates,parents=parents,seeds=short['seeds'])
    (HERE/'rp16-covid-extended.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_long_changes():
    problem = Problem.load('problems/us-covid-12week-coverage.json')
    prior = json.loads((HERE/'rp16-covid-extended.json').read_text())
    short = json.loads((HERE/'rp16-covid-amplitude.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        prefix = f'growth.{rate}.paths.changes'
        original = Scenario.from_string(prior['candidates'][prefix+'.joint'])
        for size in ('none','joint'):
            for weight in (0.,.5,2.,8.):
                model = replace(original,wave_scale=size,long_change_weight=weight)
                problem.validate_scenario(model)
                name = f'{prefix}.{size}-{weight:g}'
                candidates[name] = model.scenario_string
                if weight:
                    parents[name] = f'{prefix}.{size}-0'
                elif size=='joint':
                    parents[name] = f'{prefix}.none-0'
    assert len(set(candidates.values()))==16
    study = dict(description=(
        'COVID national growth GRUs with matched continuations. Train on the other three of '
        '2022–23 through 2025–26 holding out 2024–25 and 2025–26 separately. Learn revised '
        'admissions and ED for four recent and twelve future weeks from simulated preliminary '
        'reports. Keep weekly deviations, first-four-week change loss 2, joint peak loss 2 split '
        'equally over four and twelve weeks, 20% of future weekly loss after week four and weekly '
        'validation. Add signed log change scores for pairs four and eight weeks apart in each draw. '
        'Cross this with scaling both input histories by a common 1, 1/2 or 1/4 during training '
        'and restoring forecasts to original units before every loss. Keep labels and retrieval '
        'library unchanged. Compare archived Wednesdays with current admissions and gap-filled '
        'replays. Primary comparison averages both rates at weight 2 without scaling versus zero '
        'on WIS of the change in mean admissions from weeks 1–4 to 9–12. Check weekly WIS, peak '
        'timing and size, summer 2025, 52-week matched dates and reporting interruptions. Compare '
        'both scales to paired four-week paths extended with one training block.'),
        candidates=candidates,parents=parents,seeds=short['seeds'])
    (HERE/'rp16-covid-long-changes.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_balance():
    problem = Problem.load('problems/us-covid-12week-coverage.json')
    prior = json.loads((HERE/'rp16-covid-long-changes.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        prefix = f'growth.{rate}.paths.changes.'
        base = Scenario.from_string(prior['candidates'][prefix+'none-0'])
        for scale in ('none','joint','symmetric_joint'):
            for share in (20,50):
                model = replace(base,wave_scale=scale,tail_share=share/100)
                problem.validate_scenario(model)
                name = prefix+f'{scale}-{share}'
                candidates[name] = model.scenario_string
                if share==50:
                    parents[name] = prefix+scale+'-20'
                elif scale!='none':
                    parents[name] = prefix+'none-20'
    assert len(set(candidates.values()))==12
    study = dict(description=(
        'Train national COVID growth GRUs on the other three of 2022–23 through 2025–26, '
        'holding out 2024–25 and 2025–26. Learn revised admissions and ED shares for four '
        'recent and twelve future weeks from simulated preliminary reports. Keep historical '
        'continuations, weekly deviations, loss on signed changes and joint four and twelve '
        'week peak losses. Compare no rescaling, common multipliers 1, 1/2, 1/4 and common '
        'multipliers 2, 1, 1/2 on both input histories. Undo scaling before every loss. '
        'Give weeks 5–12 either 20% or 50% of the future weekly objective. The previous '
        'smaller waves helped 2025–26 but underpredicted 2024–25. Test symmetric scaling '
        'against both alternatives at 20%, then test 50% against 20% within each. Average '
        'the two learning rate scores. Compare weeks 5–12 admission WIS with matched weeks '
        '1–4, ED, coverage, peak week and size, changes and reversals. Keep archived gaps '
        'in the main evaluation. Replay revised fills separately. Check earlier trajectories '
        'with one, three or six missed releases. Both test seasons informed this design.'),
        candidates=candidates,parents=parents,seeds=list(range(648,656)))
    (HERE/'rp16-covid-balance.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_anchor():
    problem = Problem.load('problems/us-covid-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-covid-amplitude.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        base = Scenario.from_string(prior['candidates'][f'growth.{rate}.paths.changes.none'])
        candidates[f'{rate}.plain'] = base.scenario_string
        for arm in ('counts','both','scaled'):
            for anchor in ('default','scale','ed'):
                model = replace(base,release_dropout=.25,release_unit='all' if arm=='both' else 'count',
                                long_outages=True,empty_anchor=anchor,
                                wave_scale='joint' if arm=='scaled' else 'none')
                problem.validate_scenario(model)
                name = f'{rate}.{arm}.{anchor}'
                candidates[name] = model.scenario_string
                parents[name] = f'{rate}.{arm}.default' if anchor!='default' else f'{rate}.plain'
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'COVID national growth GRUs with weekly noise, signed change loss and 128 training continuations. '
        'Hold out 2024–25 and 2025–26 separately from 2022–23 through 2025–26. Train on simulated '
        'preliminary histories to predict revised admissions and ED for four recent and four future weeks. '
        'In addition to the usual newest-report masks, hide admissions or both feeds nationwide in 25% '
        'of training examples, half for 1–6 weeks and half for all 12. In the scaled arm hide admissions '
        'only and multiply both histories by 1, 1/2 or 1/4, reversing that factor before scoring labels. '
        'Only when all admissions are missing, start growth from zero, 20% of training Q95, or the latest '
        'ED share relative to training ED Q95 (bounded 0.02–2, fallback 0.2) times admission Q95. '
        'Primary contrast averages scores across rates for 20% versus zero with admission-only masks. '
        'Separate actual gaps on archived Wednesdays from hiding admissions when current in both seasons. '
        'Check current reports for regressions. Replay with revised fills separately.'),
        candidates=candidates,parents=parents,seeds=list(range(624,632)))
    (HERE/'rp16-covid-anchor.json').write_text(json.dumps(study,indent=2)+'\n')


def covid_forward():
    problem = Problem.load('problems/us-covid-12week-coverage.json')
    prior = json.loads((HERE/'rp16-covid-long-changes.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        prefix = f'growth.{rate}.paths.changes.'
        base = Scenario.from_string(prior['candidates'][prefix+'none-0'])
        for size in ('none','joint','admissions','ed','independent'):
            for peak in ([True,False] if size in ('none','joint') else [True]):
                model = replace(base,training_window='recent2',wave_scale=size,
                                peak_loss_weight=2. if peak else 0.,first_peak_share=.5 if peak else 0.,
                                weekly_selection=peak)
                problem.validate_scenario(model)
                name = prefix+size+('-0' if peak else '-weekly')
                candidates[name] = model.scenario_string
                if size!='none':
                    parents[name] = prefix+('none-0' if peak else 'none-weekly')
    assert len(set(candidates.values()))==14
    study = dict(description=(
        'Train national COVID growth GRUs on 2022–23 and 2023–24 for 2024–25, then 2023–24 '
        'and 2024–25 for 2025–26. Learn revised admissions and ED shares for four recent and '
        'twelve future weeks. Use 128 matched continuations from training, weekly deviations '
        'and signed change loss over the first four forecast weeks. Simulate preliminary reports '
        'from the latest training season. Only ED reporting errors exist in 2023–24, leaving '
        'training admissions at revised levels for the first fold. Revised labels use the current '
        'panel. Compare unchanged training to multiplying both input series by a common 1, 1/2 or '
        '1/4 and undoing it on predictions before scoring against unchanged labels. Also test '
        'admissions only, ED only and independent scaling. Primary contrast averages both rates '
        'with equal four and twelve week peak losses. Check removing peak losses. Score WIS in '
        'weeks 1–4, 5–8 and 9–12 on the same current-admission dates with full outcomes, peak '
        'week and size, sustained declines and reversals. Compare archived Wednesday reports '
        'with revised gap fills. Check pooling complete draws by the last 52 weekly US admissions '
        'relative to the median in the two training seasons versus equal shares.'),
        candidates=candidates,parents=parents,seeds=list(range(616,624)))
    (HERE/'rp16-covid-forward.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_paths(nearby):
    problem = Problem.load('problems/us-rsv-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for decoder in ['turn','levels']:
            base = f'{decoder}.{rate}'
            model = replace(nearby,lr=lr,save_samples=True,turn_width=float(decoder=='turn'),
                            path_basis='levels' if decoder=='levels' else 'acceleration')
            # Match the two path parameterizations on both report masking and observation noise.
            for label,drop,weight in [('usual',0.,0.),('gaps',.25,0.),('changes',0.,2.),
                                      ('gaps_light',.25,.5),('gaps_changes',.25,2.)]:
                variant = replace(model,release_dropout=drop,long_outages=bool(drop),
                                  weekly_noise=bool(weight),change_weight=weight)
                problem.validate_scenario(variant)
                name = f'{base}.{label}'
                candidates[name] = variant.scenario_string
                if label!='usual':
                    parents[name] = base+('.gaps' if drop and weight else '.usual')
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'Separate RSV GRUs with neighbor summaries and a shared season code. Compare changing growth '
        'rates and directly sampled weekly levels. Both use simulated preliminary reports and revised '
        'recent and future four weeks of RSV admissions and ED labels. Hold out 2024–25 and 2025–26 '
        'in turn from 2022–23 through 2025–26. Admissions before November 2, 2024 are unavailable in '
        'both histories and labels. Test hiding one to six weeks or all twelve weeks across the country '
        'in 25% of training episodes, with or without weekly deviations and a loss on forecast changes. '
        'Replay Wednesday reports with gaps unavailable and with retrospective fills.'),
        candidates=candidates,parents=parents,seeds=list(range(464,472)))
    (HERE/'rp16-rsv-paths.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_context(nearby):
    problem = Problem.load('problems/us-rsv-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for code in [0,4]:
            for loss,weight in [('usual',0.),('changes',2.)]:
                key = f'{rate}.code{code}.{loss}'
                for tag,mode in [('near','neighbors'),('us','national_broadcast'),
                                 ('half','neighbors_us'),('adaptive','adaptive_neighbors_us')]:
                    variant = replace(nearby,lr=lr,spatial=mode,season_code=code,save_samples=True,
                                      weekly_noise=bool(weight),change_weight=weight,
                                      release_dropout=.25,long_outages=True)
                    problem.validate_scenario(variant)
                    candidates[f'{key}.{tag}'] = variant.scenario_string
                    if tag!='near':
                        parents[f'{key}.{tag}'] = key+('.half' if tag=='adaptive' else '.near')
                    elif code==4:
                        # Repeat the original rise comparison without simulated gaps on fresh seeds.
                        regular = replace(variant,release_dropout=0.,long_outages=False)
                        problem.validate_scenario(regular)
                        candidates[f'{key}.unmasked'] = regular.scenario_string
                        parents[f'{key}.near'] = f'{key}.unmasked'
    assert len(set(candidates.values()))==36
    study = dict(description=(
        'Can a state learn when its RSV wave looks more like its four neighbors or the US? '
        'Fit RSV growth GRUs with simulated preliminary reports and revised recent and future '
        'four-week admission and ED labels on three seasons of 2022–23 through 2025–26. Hold out '
        '2024–25 and 2025–26 in turn. Mask admissions before mandatory reporting. Compare the '
        'neighbor mean, US, their equal mean and a learned state-specific weight based on '
        'differences in encoded histories. Use one weight across both outcomes and all weeks. '
        'Balance two learning rates, presence of a season summary and weekly variation with a '
        'signed change loss versus the ordinary gradual transition. Hide the latest one to six '
        'or all twelve weeks nationwide in 25% of training episodes throughout this comparison. '
        'Also repeat the four neighbor and season-summary settings without national masking to '
        'test the effect of masking and confirm the original rise-direction result with fresh '
        'seeds at fixed weekly quantiles. Replay archived Wednesday '
        'reports with and without gap fills. Primary contrast is learned versus equal weights '
        'on archived dates with current admissions, averaging matched settings. Compare against '
        'both sources alone. Check timing, reversals and issues when local and national growth disagree.'),
        candidates=candidates,parents=parents,seeds=list(range(512,520)))
    (HERE/'rp16-rsv-context.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_delays():
    problem = Problem.load('problems/us-rsv-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-rsv-context.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for context in ('near','half'):
            prefix = f'{rate}.{context}.'
            model = Scenario.from_string(prior['candidates'][f'{rate}.code0.changes.{context}'])
            assert model.long_outages and model.release_dropout==.25 and model.lookback==12
            for label,uniform,delay,code in [('original',False,0.,0),('summary',False,0.,4),
                    ('uniform',True,0.,0),('ed',False,.5,0),('both',True,.5,0)]:
                variant = replace(model,long_outages=not uniform,uniform_outages=uniform,
                                  ed_delay=delay,season_code=code)
                problem.validate_scenario(variant)
                candidates[prefix+label] = variant.scenario_string
                if label!='original':
                    parents[prefix+label] = prefix+('ed' if label=='both' else 'original')
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'Fit RSV growth GRUs with weekly variation and weight 2 on signed changes. Train with '
        'simulated preliminary reports and revised admissions and ED labels for four recent and '
        'four future weeks in three of 2022–23 through 2025–26. Hold out 2024–25 and 2025–26 in '
        'turn, masking admissions before mandatory reporting. Withhold both inputs nationwide '
        'in 25% of training episodes. Compare uniform delays of 1–12 weeks with the same 1–6 '
        'week gaps but all longer delays replaced by empty histories. Independently hide one '
        'extra ED week with probability 0 or 0.5. Average paired effects over two rates and four '
        'neighbors alone or averaged with the US. Separately confirm removing the season summary '
        'with the original delays. Primary outcomes are admission WIS on the seven late releases '
        'and ED WIS on current admission dates. Check current admissions for harm, complete paths, '
        'peak timing and size and reversals. Compare archived Wednesday reports with and without '
        'revised fills. Seven late releases are one historical interruption, not replications.'),
        candidates=candidates,parents=parents,seeds=list(range(552,560)))
    (HERE/'rp16-rsv-delays.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_levels():
    problem = Problem.load('problems/us-rsv-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-rsv-delays.json').read_text())
    candidates,parents = {},{}
    for rate in ('base','slow'):
        for spatial in ('near','half'):
            prefix = f'{rate}.{spatial}.'
            base = Scenario.from_string(prior['candidates'][prefix+'original'])
            assert base.calendar_jitter==35 and base.long_outages and base.release_dropout==.25
            for arm,mode,days in [('original','none',35),('joint','symmetric_joint',35),
                                  ('counts','symmetric_admissions',35),('ed','symmetric_ed',35),
                                  ('time','none',70),('combined','symmetric_joint',70)]:
                model = replace(base,calendar_jitter=days,wave_scale=mode)
                problem.validate_scenario(model)
                candidates[prefix+arm] = model.scenario_string
                if arm!='original':
                    parents[prefix+arm] = prefix+('time' if arm=='combined' else 'original')
    assert len(set(candidates.values()))==24
    study = dict(description=(
        'Fit RSV growth GRUs to the other three seasons of 2022–23 through 2025–26, holding out '
        '2024–25 and 2025–26 separately. Admissions before November 2, 2024 stay unavailable, leaving '
        'one training season with admissions in each fold. Learn revised recent and future four weeks '
        'of admissions and ED from simulated preliminary histories with nationwide gaps in 25% of training '
        'episodes, weekly deviations and weight 2 on signed changes. Randomly halve, retain or double '
        'both histories with the same factor per episode across all states. Reverse the factor on predictions '
        'before comparing to the unchanged labels. Primary contrast against original inputs uses training '
        'calendar shifts of up to five weeks. Check admissions alone, ED alone, and ten-week shifts with '
        'or without joint rescaling. Average scores over two learning rates and four-neighbor context alone '
        'or averaged with national context. On archived Wednesdays with current admissions measure weekly '
        'WIS, peak timing and magnitude, reversals, bias and later horizons after visible rises. Evaluate '
        'missing reports and retrospective fills separately. These seasons motivated the comparison.'),
        candidates=candidates,parents=parents,seeds=list(range(640,648)))
    (HERE/'rp16-rsv-levels.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_pulse():
    problem = Problem.load('problems/us-rsv-short-term-coverage.json')
    prior = json.loads((HERE/'rp16-rsv-delays.json').read_text())
    prefixes = [f'{rate}.half.{delay}' for rate in ('base','slow') for delay in ('original','ed')]
    candidates,parents = holiday_candidates(problem,prior,prefixes)
    study = dict(description=(
        'Can one training winter of mandatory RSV admissions teach a holiday effect better '
        'than transferring it from flu and COVID? Fit growth GRUs with national and four-neighbor '
        'context on three of 2022–23 through 2025–26, holding out 2024–25 and 2025–26 in turn. '
        'Mask admissions before November 2, 2024. Simulate preliminary reports with common gaps '
        'in 25% of training examples. Learn revised admissions and ED shares for four recent and '
        'four future weeks. Average paired effects over two rates and extra one-week ED delays '
        'in zero or half the examples. Compare learned Christmas and following-week offsets '
        'relative to the last visible report at gain 4 with no offsets and with the same forecasts '
        'adjusted using 2022 and 2023 flu and COVID admissions and RSV ED shares. Check gains 1 '
        'and 16 and no subtraction. Score archived Wednesdays with and without revised fills. '
        'Primary outcome is admission WIS over nine issues centered on Christmas. Check peak '
        'timing and size, reversals, ED, current week and other weeks. Both winters informed selection.'),
        candidates=candidates,parents=parents,seeds=list(range(608,616)))
    (HERE/'rp16-rsv-pulse.json').write_text(json.dumps(study,indent=2)+'\n')


def rsv_refit():
    problem = Problem.load('problems/us-rsv-production-coverage.json')
    prior = json.loads((HERE/'rp16-rsv-delays.json').read_text())
    candidates = {k:v for k,v in prior['candidates'].items()
                  if k.endswith('.original') or ('.half.' in k and not k.endswith('.summary'))}
    assert len(set(candidates.values()))==10
    for scenario in candidates.values():
        model = Scenario.from_string(scenario)
        problem.validate_scenario(model)
        assert model.lookback==12 and model.reconstruction_labels and model.save_samples
    study = dict(description=(
        'Research replay only. Fit RSV growth GRUs at two learning rates on 2022–23 through '
        '2025–26. Mask admissions before November 2, 2024. Use simulated preliminary reports '
        'and revised admissions and ED labels for the recent and future four weeks. Withhold '
        'both reports nationwide in 25% of training examples. Compare four neighbors alone '
        'with their average with national context, without a season summary. For the latter '
        'also vary the duration of the gaps and extra ED delays. Replay archived Wednesdays '
        'October 14 to December 9, 2026 with outcomes through December 12. Check November 12 '
        'instead of November 11 separately. Use the national and neighbor GRU with original '
        'delays as the primary source of complete paths. When admissions are current give trees '
        '25% of admission weight, splitting the rest equally between GRU and four-model parent. '
        'Use equal GRU and trees for ED. When admissions are one week late, compare equal GRU '
        'and trees on both targets against trees alone and extending the last current forecast. '
        'Check unadjusted paths from each GRU and an equal pool of the two spatial variants. '
        'These weeks informed selection. They do not cover holiday outcomes.'),
        candidates=candidates,parents={k:v for k,v in prior['parents'].items() if k in candidates},
        seeds=list(range(592,600)))
    (HERE/'rp16-rsv-refit.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_changes(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates, parents = {}, {}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for noise in (False,True):
            for weight in (0.,.5,2.):
                model = replace(flu,lr=lr,weekly_noise=noise,change_weight=weight)
                problem.validate_scenario(model)
                name = f"{rate}.{'weekly' if noise else 'shared'}.change{weight:g}"
                candidates[name] = model.scenario_string
                if noise or weight:
                    parents[name] = f'{rate}.shared.change0'
    assert len(set(candidates.values())) == 12
    study = dict(description=(
        'Fit the flu holiday MLP with a sampled level decoder, neighboring states and simulated preliminary '
        'reports on the other three of 2022–23 through 2025–26. Hold out 2024–25 and 2025–26 separately. '
        'Keep revised admissions and ED shares as reconstruction and forecast labels. Cross independent '
        'weekly deviations on top of the shared trajectory with two weights on predicting signed changes '
        'between all six pairs of forecast weeks. Keep epoch selection on ordinary weekly validation scores. '
        'Replay archived Wednesday reports with and without filling gaps.'),
        candidates=candidates,parents=parents,seeds=list(range(432,440)))
    (HERE/'rp16-flu-changes.json').write_text(json.dumps(study,indent=2)+'\n')
    study.update(seeds=list(range(472,480)),
                 candidates={k:v for k,v in candidates.items() if not k.endswith('change0.5')},
                 parents={k:v for k,v in parents.items() if not k.endswith('change0.5')},
                 description=(
        'Repeat the sampled flu holiday MLP with eight fresh paired seeds. Train on simulated preliminary '
        'reports and revised recent and future admissions and ED shares in the other three of 2022–23 '
        'through 2025–26. Hold out 2024–25 and 2025–26 in turn. Primary comparison at learning rate '
        '0.0005 adds weekly deviations and weight 2 for signed changes to the shared path. Compare '
        'state admission peak week RPS and interior peak Brier score on archived Wednesday inputs, '
        'using each model’s ranks with the same weekly draws from trees for reporting gaps and the '
        'fixed holiday network elsewhere. Check peak size and four-week total WIS, native weekly WIS, '
        'ED, gap-filled histories, individual changes and half learning rate separately.'))
    (HERE/'rp16-flu-confirm.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_persistence(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        baseline = replace(flu,lr=lr)
        candidates[rate+'.shared'] = baseline.scenario_string
        for mode,rho in [('independent',0.),('moderate',.475),('strong',.8),('learned',0.)]:
            for loss,share in [('pairs',0.),('mixed',.5)]:
                variant = replace(baseline,weekly_noise=True,weekly_rho=rho,learn_rho=mode=='learned',
                                  change_weight=2.,curvature_share=share)
                problem.validate_scenario(variant)
                name = f'{rate}.{mode}.{loss}'
                candidates[name] = variant.scenario_string
                parents[name] = rate+('.shared' if mode=='independent' and not share else '.independent.pairs')
    assert len(set(candidates.values()))==18
    study = dict(description=(
        'Flu holiday MLP, sampled levels, eight new paired seeds. Fit the other three seasons of 2022–23 '
        'through 2025–26, holding out 2024–25 and 2025–26 separately. Keep simulated preliminary inputs '
        'and revised admissions and ED labels for four recent and four future weeks. Vary lag-one '
        'correlation of weekly deviations from zero to 0.475, 0.8 or learned from context. Retain loss '
        'weight 2 for changes or split it equally between signed changes and second differences. '
        'Primary comparison at 0.0005 is learned correlation with the split loss versus independent '
        'deviations with the signed change loss. Score large reversals and peak timing with fixed weekly '
        'B7–holiday quantiles, using pooled tree quantiles when either latest report is missing. Compare '
        'trend smoothing, native forecast WIS, peak size, totals and gap-filled inputs separately.'),
        candidates=candidates,parents=parents,seeds=list(range(496,504)))
    (HERE/'rp16-flu-persistence.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_delays(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for decoder,changes in [('shared',False),('weekly',True)]:
            base = f'{rate}.{decoder}'
            for label,gaps,delay in [('usual',0.,0.),('ed',0.,.5),('common',.25,0.),('both',.25,.5)]:
                model = replace(flu,lr=lr,weekly_noise=changes,change_weight=2. if changes else 0.,
                                release_dropout=gaps,long_outages=bool(gaps),ed_delay=delay)
                problem.validate_scenario(model)
                name = f'{base}.{label}'
                candidates[name] = model.scenario_string
                if label!='usual':
                    parents[name] = base+('.common' if label=='both' else '.usual')
    assert len(set(candidates.values()))==16
    study = dict(description=(
        'Flu holiday MLP with sampled levels, with or without weekly deviations and signed change loss. '
        'In training, hide both reports nationally in 25% of episodes for one to six weeks or all history '
        'with equal probability. Independently hide one extra ED week in half of episodes. Test each '
        'mask alone, together or neither, keeping the usual state mask. Train on simulated preliminary '
        'reports and revised admissions and ED labels for four recent and four future weeks from the '
        'other three of 2022–23 through 2025–26. Hold out 2024–25 and 2025–26 separately. Replay '
        'archived Wednesday inputs with gaps unavailable and with revised fills.'),
        candidates=candidates,parents=parents,seeds=list(range(480,488)))
    (HERE/'rp16-flu-delays.json').write_text(json.dumps(study,indent=2)+'\n')


def gap_confirmation(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        base = replace(flu,lr=lr,weekly_noise=True,change_weight=2.)
        common = replace(base,release_dropout=.25,long_outages=True)
        both = replace(common,ed_delay=.5)
        variants = dict(usual=base,ed=replace(base,ed_delay=.5),common=common,both=both,
                        rare=replace(both,release_dropout=.08),short=replace(both,long_outages=False),
                        donor=replace(base,reporting_missingness=True),
                        donor_ed=replace(base,reporting_missingness=True,ed_delay=.5))
        for source in ['modern_pair','varied_pair']:
            variants[source] = replace(both,ili_training='pretrain',ili_units='own',ili_steps=200,
                                       ili_series=source,ili_path='data/processed/flu-waves-confirm-20261216.npz')
        prefix = rate+'.weekly.'
        for label,model in variants.items():
            problem.validate_scenario(model)
            candidates[prefix+label] = model.scenario_string
            if label!='usual':
                ref = dict(common='usual',ed='usual',donor='usual',donor_ed='ed',both='usual')
                parents[prefix+label] = prefix+ref.get(label,'both')
    assert len(set(candidates.values()))==20
    study = dict(description=(
        'Flu holiday MLP with weekly deviations and signed change loss. Eight new paired seeds. '
        'Hold out 2024–25 and 2025–26 separately. Fit the other three of 2022–23 through 2025–26 '
        'using simulated preliminary histories and revised admissions and ED labels for four recent '
        'and four future weeks. Compare ordinary histories with common national gaps in 25% of '
        'episodes (one to six weeks or all history with equal probability), an extra ED delay of one '
        'week in half of episodes, or both independently. Also test shorter or rarer gaps, replaying '
        'training-season donor masks with and without an extra ED delay, and 200 preliminary updates '
        'on modern or simulated waves before training with both gaps. On archived Wednesdays primary '
        'admission comparison is equal B7 and original holiday quantiles when current, otherwise equal '
        'pooled trees and the new network trained with both gaps versus trees alone during gaps. '
        'Average scores across rates within season. Compare native paths, ED, coverage, log scores, '
        'omitting four issues and using revised fills separately.'),
        candidates=candidates,parents=parents,seeds=list(range(520,528)))
    (HERE/'rp16-flu-gap-confirm.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_sources(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        model = replace(flu,lr=lr)
        candidates[rate+'.none'] = model.scenario_string
        for steps in [200,600]:
            for source in ['modern_pair','lab_pair','matched_lab_pair','matched_rate_pair']:
                name = f'{rate}.{steps}.{source}'
                variant = replace(model,ili_training='pretrain',ili_units='own',ili_series=source,
                                  ili_path='data/processed/flu-sources-20261216.npz',ili_steps=steps)
                problem.validate_scenario(variant)
                candidates[name] = variant.scenario_string
                parents[name] = (rate+'.none' if source=='modern_pair' else
                                 f'{rate}.{steps}.matched_lab_pair' if source=='matched_rate_pair'
                                 else f'{rate}.{steps}.modern_pair')
    assert len(set(candidates.values()))==18
    study = dict(description=(
        'Flu holiday MLP, shared encoder with temporary heads predicting each input source four weeks ahead. '
        'Compare ordinary fitting, extra encoder updates on modern fitting weeks, and paired historical '
        'lab positivity and ILI before August 2022. On identical state-weeks compare lab positivity and '
        'FluSurv-NET rates alongside ILI. Discard auxiliary heads, then fit the same sampled network on '
        'simulated preliminary histories and revised admissions and ED labels from three seasons of '
        '2022–23 through 2025–26. Hold out 2024–25 and 2025–26 in turn and replay Wednesday inputs with '
        'and without filling gaps.'),
        candidates=candidates,parents=parents,seeds=list(range(440,448)))
    (HERE/'rp16-flu-sources.json').write_text(json.dumps(study,indent=2)+'\n')


def flu_waves(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        model = replace(flu,lr=lr)
        candidates[rate+'.none'] = model.scenario_string
        for steps in [200,600]:
            for source,reference in [('modern_pair',None),('winter_pair','modern_pair'),
                                     ('varied_pair','winter_pair'),('async_pair','varied_pair')]:
                name = f'{rate}.{steps}.{source}'
                variant = replace(model,ili_training='pretrain',ili_units='own',ili_series=source,
                                  ili_path='data/processed/flu-waves-20261216.npz',ili_steps=steps)
                problem.validate_scenario(variant)
                candidates[name] = variant.scenario_string
                parents[name] = f'{rate}.{steps}.{reference}' if reference else rate+'.none'
    assert len(set(candidates.values()))==18
    study = dict(description=(
        'Pretrain the flu holiday MLP encoder to forecast two synthetic signals using temporary heads. '
        'Compare single winter peaks, early or late or double peaks, and those diverse peaks with '
        'geographically correlated timing shifts. Compare no pretraining and equally many extra steps '
        'on the modern training split. Discard pretraining heads. Fit on simulated preliminary reports '
        'and revised recent and future four weeks of admissions and ED shares from the other three of '
        '2022–23 through 2025–26. Hold out 2024–25 and 2025–26 separately. Replay Wednesday inputs '
        'with and without gap fills.'),
        candidates=candidates,parents=parents,seeds=list(range(456,464)))
    (HERE/'rp16-flu-waves.json').write_text(json.dumps(study,indent=2)+'\n')


def wave_confirmation(flu):
    problem = Problem.load('problems/us-flu-short-term-coverage.json')
    candidates,parents = {},{}
    for rate,lr in [('base',.0005),('slow',.00025)]:
        for decoder,noise in [('shared',False),('weekly',True)]:
            for label,delay in [('usual',0.),('delayed',.5)]:
                base = f'{rate}.{decoder}.{label}'
                original = replace(flu,lr=lr,weekly_noise=noise,change_weight=2. if noise else 0.,ed_delay=delay)
                candidates[base+'.none'] = original.scenario_string
                for source in ['modern_pair','varied_pair']:
                    variant = replace(original,ili_training='pretrain',ili_units='own',ili_steps=200,
                                      ili_series=source,ili_path='data/processed/flu-waves-confirm-20261216.npz')
                    problem.validate_scenario(variant)
                    candidates[base+'.'+source] = variant.scenario_string
                    parents[base+'.'+source] = base+'.none'
    assert len(set(candidates.values()))==24
    study = dict(description=(
        'Repeat flu holiday MLP transfer with eight fresh paired seeds and 96 newly simulated seasons. '
        'Compare no pretraining, 200 extra updates on the fitting seasons and 200 updates on simulated '
        'early, late and double waves. Discard the temporary heads. On three seasons of 2022–23 through '
        '2025–26 train on simulated preliminary histories and revised admissions and ED shares for four '
        'recent and four future weeks. Hold out 2024–25 and 2025–26 separately. Primary contrast is '
        'varied waves versus no pretraining, averaged over two learning rates in the original shared '
        'decoder with ordinary inputs. Compare raw and log admission WIS overall and at leads two and '
        'three on archived Wednesday reports. Test transfer with the newest ED week hidden in half of '
        'training episodes, with weekly deviations and signed change loss, and both. Check timing, '
        'reversals, gap fills, and the B7 blend with fixed tree forecasts during delays.'),
        candidates=candidates,parents=parents,seeds=list(range(504,512)))
    (HERE/'rp16-flu-wave-confirm.json').write_text(json.dumps(study,indent=2)+'\n')


def main():
    flu = live('live16-flu.json', 'Bq.exact.levels')
    flu_changes(flu)
    flu_persistence(flu)
    flu_delays(flu)
    gap_confirmation(flu)
    flu_synchrony()
    flu_pulse()
    flu_release()
    flu_refit()
    flu_forward()
    flu_winter()
    flu_sources(flu)
    flu_waves(flu)
    wave_confirmation(flu)
    build('flu', 'us-flu-short-term-coverage', {
        'holiday': flu,
        'holiday-jitter': replace(flu, calendar_jitter=35, fixed_holidays=True),
    })
    national = live('live16-gru.json', 'own.slow-gru-national-turn.code0')
    covid_paths(national)
    covid_outages(national)
    covid_turns(national)
    covid_movement()
    covid_amplitude()
    covid_anchor()
    covid_pulse()
    covid_refit()
    covid_extended()
    covid_long_changes()
    covid_balance()
    covid_forward()
    nearby = live('live16-gru.json', 'own.base-gru-neighbors-turn.code4')
    rsv_paths(nearby)
    rsv_context(nearby)
    rsv_delays()
    rsv_levels()
    rsv_pulse()
    rsv_refit()
    build('joint', 'us-respiratory-joint-short-term-coverage', {
        'national-growth': national,
        'national-direct': replace(national, decoder='quantile', turn_width=0),
        'neighbors-growth': nearby,
        'neighbors-direct': replace(nearby, decoder='quantile', turn_width=0),
    })
    build('cross', 'us-respiratory-joint-short-term-coverage', {
        'national-summary-growth': replace(national, season_code=4),
        'national-summary-direct': replace(national, season_code=4, decoder='quantile', turn_width=0),
        'neighbors-plain-growth': replace(nearby, season_code=0),
        'neighbors-plain-direct': replace(nearby, season_code=0, decoder='quantile', turn_width=0),
    }, cross=True)


if __name__ == '__main__':
    main()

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


def build(key, problem, models):
    p = Problem.load(f'problems/{problem}.json')
    candidates, parents = {}, {}
    for architecture, model in models.items():
        for rate, lr in [('base', .0005), ('slow', .00025)]:
            base = f'{architecture}.{rate}'
            for mix, bag, far in [('equal', 0., 0.), ('seasons', .75, 0.), ('later', 0., .70), ('both', .75, .70)]:
                s = replace(model, lr=lr, season_bag=bag, far_share=far)
                p.validate_scenario(s)
                name = f'{base}.{mix}'
                candidates[name] = s.scenario_string
                if mix != 'equal':
                    parents[name] = f'{base}.equal'
    assert len(candidates) == len(set(candidates.values()))
    study = dict(description='Train on three of the 2022–23 through 2025–26 seasons, holding out 2024–25 and 2025–26 in turn. Simulated preliminary histories, revised four recent and four future weeks of admissions and ED labels. Vary season weights and weight on forecast horizons 2–3 in training only. Unchanged validation, reporting corrections and scoring.',
                 parents=parents, seeds=list(range(416, 424)), candidates=candidates)
    path = HERE / f'rp16-{key}.json'
    path.write_text(json.dumps(study, indent=2) + '\n')
    print(path, len(candidates), len(candidates) * len(study['seeds']))


def main():
    flu = live('live16-flu.json', 'Bq.exact.levels')
    build('flu', 'us-flu-short-term-coverage', {
        'holiday': flu,
        'holiday-jitter': replace(flu, calendar_jitter=35, fixed_holidays=True),
    })
    national = live('live16-gru.json', 'own.slow-gru-national-turn.code0')
    nearby = live('live16-gru.json', 'own.base-gru-neighbors-turn.code4')
    build('joint', 'us-respiratory-joint-short-term-coverage', {
        'national-growth': national,
        'national-direct': replace(national, decoder='quantile', turn_width=0),
        'neighbors-growth': nearby,
        'neighbors-direct': replace(nearby, decoder='quantile', turn_width=0),
    })


if __name__ == '__main__':
    main()

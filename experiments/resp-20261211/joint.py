"""Generate the six-target comparison for us-respiratory-joint-short-term-coverage."""
from dataclasses import replace
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from chromantis.model.scenario import Scenario
from chromantis.problem import Problem


def main():
    problem = Problem.load(ROOT / 'problems/us-respiratory-joint-short-term-coverage.json')
    previous = HERE.parent / 'covid-rsv-search-20261124'
    recipes = {
        'flu-B': (HERE.parent / 'flu-structure-20261207/round-01.json', 'ref.B.nm10'),
        'covid-T': (previous / 'covid-round-07.json', 'T.joint'),
        'rsv-Bw': (previous / 'rsv-round-11.json', 'Bw.nat.joint'),
    }
    candidates, parents = {}, {}
    for family, (file, source) in recipes.items():
        base = Scenario.from_string(json.loads(file.read_text())['candidates'][source])
        for arm, fit, head in [('independent', 'pathogen', 'shared'),
                               ('shared', 'all', 'shared'), ('separate-heads', 'all', 'pathogen')]:
            scenario = replace(base, fit_partition=fit, head_sharing=head)
            problem.validate_scenario(scenario)
            if problem.input_names(scenario.input_set) != problem.targets or scenario.decoder != 'quantile':
                raise ValueError('Every arm requires the same six input histories and direct quantile forecasts')
            name = f'{family}.{arm}'
            candidates[name] = scenario.scenario_string
            if arm != 'independent':
                parents[name] = f'{family}.independent'
    description = (
        'All arms read six histories and learn finalized admissions and ED shares for flu, COVID and RSV. '
        'RSV admissions before November 2, 2024 are masked. Each of 2024-25 and 2025-26 is held out in turn, '
        'training on the other three seasons of 2022-23 through 2025-26. All use simulated preliminary histories, '
        'reconstruction labels for the last four weeks and direct quantiles. Flu-B masks the latest week 10% '
        'of the time and shares information with neighbors. COVID-T uses a GRU, simulated errors 25% of the time '
        'and real report pairs for the trees. RSV-Bw uses an MLP. Both use national summaries. '
        'Each family compares three independent pathogen networks against one shared encoder with a shared '
        'or pathogen-specific decoder. Evaluation uses tree-adjusted archived Wednesday reports with gaps '
        'filled from later data. Score every disease separately, including ED share and peak weeks.'
    )
    study = dict(description=description, candidates=candidates, parents=parents, seeds=list(range(144, 152)))
    (HERE / 'rp11-joint.json').write_text(json.dumps(study, indent=2) + '\n')


if __name__ == '__main__':
    main()

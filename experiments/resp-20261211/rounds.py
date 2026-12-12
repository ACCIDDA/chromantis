"""Generate matched respiratory pilot studies. The older flu recipes are frozen in round 1."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
parents = json.loads((HERE.parent / 'flu-structure-20261207/round-01.json').read_text())['candidates']
BASE = {name.split('.')[0] if not name.startswith('ref.') else 'B': spec for name, spec in list(parents.items())[:3]}


def change(recipe, **kw):
    options = dict(item.split('=', 1) for item in recipe.split(','))
    return ','.join(f'{k}={v}' for k, v in (options | kw).items())


def write(name, variants, pairs, description, seeds=range(144, 152), guards=True):
    for suffix in (['', '-early', '-late'] if guards else ['']):
        study = dict(description=description, parents=pairs, seeds=list(seeds),
                     candidates={k: change(v, error_reference='2025-2026') if suffix else v for k, v in variants.items()})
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


if __name__ == '__main__':
    calendar()

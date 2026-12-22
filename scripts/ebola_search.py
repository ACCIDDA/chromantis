"""Score the BDBV forecast-step searches (ebola_variants.sbatch, ebola_search.sbatch) on the six replayed rounds.

Every file starts from the same sitrep nowcast draws of its round (reference dates 31 Oct - 5 Dec) and
differs only in the models that forecast the 4 weeks after the round's last data week. References on the
same weeks: the flat forecast (mean of the last 3 nowcast weeks, scripts/ebola_forecast_tests.py) and the
production replay (3 recipes x 4 seeds, data/ebola/replay/<release>/sitrep).
Score: mean WIS from 23 sample quantiles on the 20 Dec release (natural scale, lower is better), forecast
weeks at least two weeks old in that release, location-weeks every file covers; `relative` = geometric mean
over country, province and health zone of WIS / flat WIS (below 1 beats flat). `early` uses the rounds
31 Oct - 21 Nov only, `late` the rounds 28 Nov and 5 Dec (selection on early, check on late).

    .venv/bin/python scripts/ebola_search.py [FOLDER ...]   # default: data/ebola/search data/ebola/variants
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score_ebola_hub import score_file, truth_at

LEVELS = {0: 'country', 1: 'province', 2: 'health zone'}
LATE = {'2026-11-28', '2026-12-05'}


def files(folders):
    out = [('flat3', f) for f in Path('data/ebola/forecast-tests/flat3_k30').glob('*.csv')]
    out += [('production_replay_12models', f) for f in Path('data/ebola/replay').glob('2026-*/sitrep/hub/model-output/*/*.csv')]
    for folder in folders:
        for f in Path(folder).glob('*/2026-*/**/hub/model-output/*/*.csv'):
            out.append((f'{Path(folder).name}/{f.relative_to(folder).parts[0]}', f))
    return out


def table(s):
    t = s.pivot_table(index='model', columns='level', values='wis')[list(LEVELS.values())]
    t['relative'] = np.exp(np.log(t / t.loc['flat3']).mean(1))
    t['NK'] = s[s.location == 'CD-NK'].groupby('model').wis.mean()
    t['country cov90'] = s[s.level == 'country'].groupby('model').in90.mean()
    return t


def main():
    release, truth, newest = truth_at('2026-12-20')
    folders = sys.argv[1:] or ['data/ebola/search', 'data/ebola/variants']
    rows = [x for name, f in files(folders) for x in score_file(f, truth, newest, model=name)]
    s = pd.DataFrame(rows)
    s = s[(s.role == 'forecast') & (s.lag_in_release >= 2)]
    rounds = s.groupby('model').reference_date.nunique()
    s = s[s.model.isin(rounds[rounds == 6].index)]   # only complete candidates
    s['level'] = s.location.str.count('-').map(LEVELS)
    key = ['reference_date', 'location', 'week']
    s = s[s.groupby(key).model.transform('nunique') == s.model.nunique()]
    out = Path('data/ebola/search-scores-2026-12-20.csv')
    s.to_csv(out, index=False)
    t = table(s).join(table(s[~s.reference_date.isin(LATE)])[['relative']].rename(columns={'relative': 'early'}))
    t = t.join(table(s[s.reference_date.isin(LATE)])[['relative']].rename(columns={'relative': 'late'}))
    pd.set_option('display.width', 200)
    print(f'{s.model.nunique()} files with all six rounds; {s[s.model == "flat3"].shape[0]} location-weeks each')
    print(t.sort_values('relative').round(3).to_string())
    t.round(4).to_csv(out.with_name('search-summary-2026-12-20.csv'))


if __name__ == '__main__':
    main()

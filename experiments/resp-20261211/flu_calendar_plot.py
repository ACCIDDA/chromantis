"""Draw the paired calendar confirmation from the three completed comparison logs."""
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_logs(paths):
    rows, paired = [], {}
    for path in paths:
        season = view = None
        for line in Path(path).read_text().splitlines():
            if line.startswith('rp11-repeat'):
                view = line.split()[-1]
                source = line.split()[1]
                assert view in ('corrected', 'half') and '48 members' in line
                assert source in ('reported', 'prescribed')
            elif ' tasks ' in line and 'near peak' in line:
                season, _, n, _, _, peaks, _, rising = line.split()
            elif view == 'corrected' and (match := re.fullmatch(
                    r'(202\d-202\d) (\S+) vs shift \[(.*?)\] \[(.*?)\]', line)):
                fold, name, changes, twice = match.groups()
                paired[fold, name] = [*np.fromstring(changes, sep=' '), *np.fromstring(twice, sep=' ')]
            elif line == 'Equal-season mean':
                season = None
            elif season and (found := re.fullmatch(r'(\S+) \[(.*?)\] \[(.*?)\]', line)):
                name, scores, span = found.groups()
                values = np.fromstring(scores, sep=' ')
                assert len(values) == (9 if source == 'reported' else 6)
                lo, hi = np.fromstring(span, sep=' ')
                rows.append(dict(season=season, calendar=name, correction=view, reports=source,
                                 tasks=int(n), peak_tasks=int(peaks), wis=values[0], peak_wis=values[1],
                                 before=values[2], after=values[3], cover90=values[4], peak_cover90=values[5],
                                 rise_wis=values[6] if len(values) > 6 else np.nan,
                                 rise_cover90=values[7] if len(values) > 6 else np.nan,
                                 above95_rising=values[8] if len(values) > 6 else np.nan,
                                 min_pct_excluding_four_weeks=lo, max_pct_excluding_four_weeks=hi))
    t = pd.DataFrame(rows)
    assert len(t) == 48 and not t.duplicated(['season', 'calendar', 'correction']).any()
    assert (t.groupby('season').tasks.nunique() == 1).all()
    assert len(paired) == 12
    for i, column in enumerate(['wis_change_pct', 'peak_change_pct', 'twice_se_pct', 'peak_twice_se_pct']):
        t[column] = [paired[row.season, row.calendar][i] if row.correction == 'corrected'
                     and (row.season, row.calendar) in paired else np.nan for row in t.itertuples()]
    return t


def draw(t):
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    fig.subplots_adjust(left=.245, right=.97, top=.77, bottom=.30, wspace=.15)
    navy, grey = '#15364c', '#435c70'
    fig.text(.04, .924, 'Flu admissions   /   When does the calendar help?', weight='bold', size=19, color=navy)
    fig.text(.04, .868, 'Change in weighted interval score for log(1 + admissions) relative to shifted training dates. Negative values indicate better forecasts.',
             size=11, color=grey)
    colors = ['#ad5033', '#ce9037', '#00776c', '#24569a']
    labels = ['Exact dates with holidays', 'No calendar', 'Half exact, half no calendar',
              'Half exact, half shifted', 'Switch on unusual ED activity']
    order = ['exact', 'none', 'exact+none', 'exact+shift', 'adaptive']
    seasons = sorted(t.season.unique())
    for ax, metric, title in zip(axes, ['wis', 'peak_wis'], ['October–May', 'Within 14 days of each state’s peak']):
        table = t[t.correction == 'corrected'].pivot(index='calendar', columns='season', values=metric)
        changes = 100 * (table.loc[order] / table.loc['shift'] - 1)
        ax.set_title(title, color=navy, size=13, weight='bold', pad=10)
        ax.axvline(0, color=grey, lw=1)
        for i, (season, color) in enumerate(zip(seasons, colors)):
            kind = 'simulated' if i < 2 else 'archived'
            ax.scatter(changes[season], np.arange(len(order)) + (i - 1.5) * .17, c=color,
                       label=f'{season[:4]}–{season[-2:]}  {kind}', s=43, marker='o' if i < 2 else 'D', zorder=3)
        ax.set_ylim(len(order) - .5, -.5)
        ax.set_yticks(range(len(order)), labels if ax == axes[0] else [''] * len(order))
        ax.tick_params(length=0, pad=8, colors=grey)
        ax.xaxis.set_major_formatter('{x:g}%')
        for j in range(len(order)-1):
            ax.axhline(j + .5, color='#dae4e8', lw=.8)
        ax.grid(axis='x', color='#e6edf1')
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center left', bbox_to_anchor=(.03, .815),
               frameon=False, ncols=4, fontsize=10.5)
    notes = [
        'Each forecast mixes 48 fits from two sampled models and a direct quantile model. The reference shifts training dates up to 35 days and omits holidays.',
        'Each model trained on the other three seasons of 2022–23 through 2025–26. Training used simulated preliminary reports and finalized admissions and emergency visit shares.',
        'Evaluation covers states and DC at horizons 0–3 weeks, with full reporting corrections. Earlier seasons use three simulated histories based on 2025–26 reporting.',
        'Later seasons use Wednesday archives with gaps filled from later data. All evaluations except 2025–26 include later training seasons.',
        'The switch uses shifted dates alone when the four-week flu emergency visit share falls outside its historical range. Otherwise it keeps the half exact, half shifted mix.',
        'The switch had no eligible weeks in 2024–25. The exact-date models include holidays, so this comparison combines the effects of dates and holidays.',
    ]
    for i, note in enumerate(notes):
        fig.text(.04, .215 - i * .034, note, color=grey, size=9.7)
    output = Path('output/resp-20261211')
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'flu-calendar.png', dpi=155, bbox_inches='tight', pad_inches=.25)
    t.to_csv(output / 'flu-calendar.csv', index=False)


if __name__ == '__main__':
    draw(read_logs(sys.argv[1:]))

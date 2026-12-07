"""Score the end-to-end replay of past BDBV rounds (ebola_replay.sbatch) against one hub release.

For each round from 31 Oct to 5 Dec, four files are compared on the same location-weeks:
- submitted: the file we sent to the hub that round (its first forecast_date), made with the
  pipeline of that day (release-pair nowcast until 21 Nov, the half daily-delay mix after; recipes
  and input noise as then);
- replay, release-pair nowcast (`pairs`, used until the 21 Nov round, today's version of it): today's
  pipeline, sampled from release-pair draws only;
- replay, old nowcast: today's pipeline (3 recipes x 4 seeds, input noise 0.5, retrained on the panel
  built from the release the round used) with the `mix` nowcast (half national daily-delay trend,
  half release-pair);
- replay, new nowcast: the same 12 fitted models, sampled from the `sitrep` nowcast draws (half
  province trends fitted to the hub and the INSP situation reports posted by the round's forecast date,
  half release-pair).
The three replay files share their trained models; only the nowcast draws the models start from differ.

Score: WIS from 23 sample quantiles, natural scale, lower is better, averaged over location-weeks
that ended at least two weeks before the scoring release's newest week (younger weeks are still far
from complete). Nowcast weeks (up to the round's last data week) and forecast weeks are kept apart.

    .venv/bin/python scripts/ebola_replay.py [RELEASE]     # default: the latest release in the hub clone
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from score_ebola_hub import HUB, score_file, truth_at

REPLAY = Path('data/ebola/replay')
LEVELS = {0: 'country', 1: 'province', 2: 'health zone'}
VERSIONS = {'submitted': ('Submitted file', '#8a8984'), 'pairs': ('Replay, release-pair nowcast', '#1baa9c'), 'mix': ('Replay, old nowcast (mix)', '#eb6834'),
            'sitrep': ('Replay, new nowcast (sitrep)', '#2a78d6')}


def main():
    release, truth, newest = truth_at(sys.argv[1] if len(sys.argv) > 1 else None)
    rows = []
    for d in sorted(REPLAY.glob('2026-*')):
        for n in ('pairs', 'mix', 'sitrep'):
            for f in (d / n / 'hub/model-output').glob('*/*.csv'):
                rows += score_file(f, truth, newest, model=n)
    refs = sorted({r['reference_date'] for r in rows})
    for ref in refs:
        rows += score_file(HUB / f'model-output/ACCIDDA-Chromantis/{ref}-ACCIDDA-Chromantis.csv', truth, newest, 'submitted')
    s = pd.DataFrame(rows)
    s = s[s.forecast_date == s.groupby(['model', 'reference_date']).forecast_date.transform('min')]
    s = s[(s.lag_in_release >= 2) & (s.forecast_date <= release)]
    s['level'] = s.location.str.count('-').map(LEVELS)
    key = ['reference_date', 'location', 'week']
    common = s.groupby(key).model.nunique() == s.model.nunique()   # location-weeks every version covers
    s = s.set_index(key)[common.reindex(s.set_index(key).index).to_numpy()].reset_index()
    out = REPLAY / f'scores-{release}.csv'
    s.to_csv(out, index=False)

    table = s.pivot_table(index=['role', 'level'], columns='model', values='wis', aggfunc='mean')
    table['location-weeks'] = s[s.model == 'sitrep'].groupby(['role', 'level']).size()
    table['rounds'] = s[s.model == 'sitrep'].groupby(['role', 'level']).reference_date.nunique()
    print(f'Mean WIS on the {release} release, weeks at least 2 weeks old, location-weeks all three files cover')
    print(table[list(VERSIONS) + ['location-weeks', 'rounds']].round(3).to_string())
    cov = s[s.level == 'country'].groupby(['role', 'model']).in90.mean().unstack().round(2)
    print('\nCountry, share of weeks inside the 90% interval\n', cov.to_string())
    by_round = s[s.level == 'country'].pivot_table(index=['reference_date', 'role'], columns='model', values='wis').round(1)
    print('\nCountry WIS by round\n', by_round[list(VERSIONS)].to_string())
    table.round(4).to_csv(REPLAY / f'summary-{release}.csv')

    g = s.groupby(['role', 'level', 'reference_date', 'model']).wis.mean()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for i, role in enumerate(['nowcast', 'forecast']):
        for j, lev in enumerate(LEVELS.values()):
            ax = axes[i, j]
            for m, (label, color) in VERSIONS.items():
                if (role, lev) in g.index:
                    v = g[role, lev].xs(m, level='model') if m in g[role, lev].index.get_level_values('model') else None
                    if v is not None:
                        ax.plot(pd.to_datetime(v.index), v.values, 'o-', color=color, lw=1.8, ms=5, label=label)
            ax.set_title(f'{lev}, {role} weeks', loc='left', fontsize=10.5)
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', color='#e4e3df', lw=.8)
            ax.tick_params(axis='x', labelrotation=45, labelsize=8)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        axes[i, 0].set_ylabel('Mean WIS (lower is better)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(f'Past rounds replayed end to end, scored on the {release} release (weeks at least two weeks old); '
                 'x = round reference date.\nBoth replays use the same 12 models retrained on the data as it stood at the '
                 'round; only the nowcast differs. Grey: the file submitted that round.', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(REPLAY / f'replay-{release}.png', dpi=150)
    national(release, truth)
    print(out, REPLAY / f'replay-{release}.png', REPLAY / f'national-{release}.png')


def national(release, truth):
    """One panel per round: national median and 90% interval of each replay file, and the counts."""
    rounds = sorted(REPLAY.glob('2026-*'))
    fig, axes = plt.subplots(1, len(rounds), figsize=(3.6 * len(rounds), 4.2), sharey=True)
    now = truth.xs('CD', level='location')
    for ax, d in zip(axes, rounds):
        for m in ('pairs', 'mix', 'sitrep'):
            label, color = VERSIONS[m]
            x = pd.read_csv(d / m / 'summary.csv')
            x = x[x.location == 'CD']
            w = pd.to_datetime(x.week)
            ax.fill_between(w, x.q05, x.q95, color=color, alpha=.12, lw=0)
            ax.plot(w, x['median'], color=color, lw=1.8, label=label + ', median and 90%')
        made = pd.read_csv(d / 'sitrep' / 'summary.csv')
        made = made[(made.location == 'CD') & made.reported.notna()]
        ax.plot(pd.to_datetime(made.week), made.reported, color='#52514e', ls='--', marker='o', ms=3, mfc='white', lw=1,
                label='Reported at the round\'s release')
        n = now[now.index >= '2026-09-26']
        ax.plot(pd.to_datetime(n.index), n.values, color='#0b0b0b', marker='o', ms=3, lw=1.3, label=f'Reported in {release} release')
        last = pd.Timestamp(made.week.max())
        ax.axvline(last, color='#52514e', lw=.8, ls=':')
        ax.set_title(f'Round {(last + pd.Timedelta(weeks=1)).date()}\nrelease {d.name}', loc='left', fontsize=9.5)
        ax.set_xlim(pd.Timestamp('2026-09-26'), pd.Timestamp('2026-12-26'))
        ax.grid(axis='y', color='#e4e3df', lw=.8)
        ax.tick_params(axis='x', labelrotation=45, labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('DRC confirmed cases per week (symptom onset)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle('Replayed rounds, national: the same 12 retrained models started from each nowcast. Left of the dotted '
                 'line (the round\'s last data week): nowcast; right of it: 4-week forecast.', x=.01, ha='left', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(REPLAY / f'national-{release}.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

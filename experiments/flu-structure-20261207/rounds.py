"""Recipes of the flu structure study (flu-structure-20261207); writes one study file per round and problem.

Parents are the members of masked candidate A from the flu search (experiments/flu-search-20261120): Bq.smp.ll1.nm10,
ref.B.nm10, Ar.peak.nokinsa.nm10. Every child is one parent plus named changes. The parents are re-trained in the same
round, on the same seeds and code, so a difference comes from the change alone, not from code drift since 23 Nov.
Main files (round-NN.json) carry no error_reference (leak-free errors, as in the flu search); guard files add
error_reference=2025-2026 for the prescribed 2023-24 guard problem.

    python3 experiments/flu-structure-20261207/rounds.py 1
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
# The flu search's own rounds.py, loaded under another name (both files are called rounds.py).
_spec = importlib.util.spec_from_file_location('flu_search_rounds', HERE.parent / 'flu-search-20261120' / 'rounds.py')
search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(search)

for n in sorted(search.ROUNDS):
    search.ROUNDS[n]['build']()
derive, add_covariates = search.derive, search.add_covariates
MEMBERS = ('Bq.smp.ll1.nm10', 'ref.B.nm10', 'Ar.peak.nokinsa.nm10')
SAMPLED = ('Bq.smp.ll1.nm10', 'Ar.peak.nokinsa.nm10')
SEEDS = list(range(44, 52))
R, PARENT, ROUNDS = {}, {}, {}


def put(name, recipe, parent=None):
    if name in R:
        raise ValueError(f'duplicate {name}')
    R[name] = recipe
    if parent:
        PARENT[name] = parent


def round1():
    for m in MEMBERS:
        put(m, search.R[m])
    # Growth head: paths built from a level, a growth rate and weekly changes in growth (decoder=growth).
    # Sampled members only: on ref.B it would also swap direct quantiles for samples (two changes).
    for m in SAMPLED:
        put(f'{m}.growth', derive(R[m], decoder='growth'), m)
    for m in MEMBERS:
        # Whole-signal dropout: a quarter of training episodes lose all of admissions or all of ED share.
        put(f'{m}.sd25', derive(R[m], signal_dropout=0.25), m)
        # ILINet and lab positivity as inputs, with preliminary training histories (artificial reporting errors on
        # covariates too, error_signals=all); round 22 of the flu search gave them mature histories.
        ilab = derive(add_covariates(R[m], 'ilinet', 'clinical_lab'), error_signals='all')
        put(f'{m}.ilab', ilab, m)
        # Same, and the dropout may also remove a whole covariate.
        put(f'{m}.ilab.sd25', derive(ilab, signal_dropout=0.25), f'{m}.ilab')


def round2():
    # Round 1 verdict: every child level or worse. The growth head was level on both sampled members (-0.8% and -2.2%,
    # 2 SE 1.9% and 6.1%) but lowered rising-week WIS by ~7% on both, beyond 2 SE. More seeds decide it under the same
    # rule; ref.B.nm10 is re-run too so masked candidate A and A with growth members are compared as mixtures.
    return list(MEMBERS) + [f'{m}.growth' for m in SAMPLED]


def round3():
    # Season context (user, 7 Dec: a season is a few shared draws; scripts/season_structure.py found that the current
    # season's progress in other states lowers the peak-window error of a boosted-tree forecaster by 8%, in both held-out
    # seasons, while costing falling weeks). season_context=1 gives the network 8 features from its admissions input
    # window: own drop from the window maximum and weeks since it, national and 8-nearest-state means of those and of
    # the share apparently past their peak. On each member and on the growth-head members. Parents are round 1's fits
    # (seeds 44-51): the change is additive and leaves the parents' code path untouched.
    for m in MEMBERS:
        put(f'{m}.season', derive(R[m], season_context=1), m)
    for m in SAMPLED:
        put(f'{m}.growth.season', derive(R[f'{m}.growth'], season_context=1), f'{m}.growth')


def round4():
    # User (7 Dec): NHSN reporting in the first season (2022-23) was poor and it may not help. training_window=last2
    # keeps the latest two non-held-out seasons of each fold, which drops 2022-23 in every fold (main: 2023-24 + 2025-26
    # for 2024-25, 2023-24 + 2024-25 for 2025-26; guard: 2024-25 + 2025-26). Parents from rounds 1-2 (seeds 44-51).
    for m in MEMBERS:
        put(f'{m}.no2223', derive(R[m], training_window='last2'), m)
    for m in SAMPLED:
        put(f'{m}.growth.no2223', derive(R[f'{m}.growth'], training_window='last2'), f'{m}.growth')


def round5():
    # Checks of 8 Dec (scripts/flu_peak_checks.py): ILI pretraining made Bq.smp.ll1 more overconfident at the season high, and
    # masked A under-forecasts the Christmas week by ~0.3 log in all three held-out seasons. Production removed the calendar
    # inputs on 2 Dec because the networks had learned a typical season timing (a December turn this early season). The
    # user (8 Dec) asked for these one-recipe findings to be tested properly. Per member, parents from round 1 (seeds 44-51):
    # cal0 = no calendar inputs (annual_calendar=0, as in the 5 Dec submission); hol = holiday-window features only
    # (holiday_calendar=1: Christmas/New Year and Thanksgiving near the forecast, zero elsewhere); ili = pre-2022 ILINet
    # forecasting pretraining (flu search round 11 settings) with the calendar; ili.cal0 = the same pretraining without
    # calendar (does pretraining hurt through the calendar, i.e. by teaching 12 seasons of typical timing?).
    ili = dict(ili_training='pretrain', ili_units='flu_scaled', ili_steps=1200)
    for m in MEMBERS:
        put(f'{m}.cal0', derive(R[m], annual_calendar=0), m)
        put(f'{m}.hol', derive(R[m], holiday_calendar=1), m)
        put(f'{m}.ili', derive(R[m], **ili), m)
        put(f'{m}.ili.cal0', derive(R[m], annual_calendar=0, **ili), m)


def round6():
    # Queued (8 Dec, evening) to follow round 5 on the GPUs, before its scores: the calendar choice is a production
    # question (the 5 Dec submission already runs without calendar), so cal0 and hol get seeds 52-67 to be compared as
    # 24-seed mixtures with masked candidate A (parents on seeds 52-67 from round 2). This measures, it does not select:
    # a release change still needs the pre-registered rule on the paired seeds.
    return [f'{m}.{c}' for c in ('cal0', 'hol') for m in MEMBERS]


def round7():
    # Round 5 verdicts (8 Dec, evening): removing the calendar costs +3.5-4.7% on the main problem and +8-14% on the 2023-24
    # guard for all three members (beyond 2 SE over seeds); holiday-window features in place of the calendar cost less but
    # still lose (guard +5.6-7.8%). ILI pretraining stays within seed noise. So the annual calendar carries real information,
    # while production removed it on 2 Dec because it ties the turn to the typical date and 2026-27 is early. Two ways to
    # keep the information with less timing lock-in: calendar_jitter shifts each training example's date by a random
    # offset (+/-14 or +/-35 days) so the network can only use the date coarsely; holiday_append keeps the calendar and adds
    # the holiday-window columns. Each also runs on a 2022-23 guard (early peak, late Nov-early Dec; trained on 2023-24 to
    # 2025-26), the one past season shaped like 2026-27, with the parents and cal0 retrained there as well.
    for m in MEMBERS:
        put(f'{m}.cj14', derive(R[m], calendar_jitter=14), m)
        put(f'{m}.cj35', derive(R[m], calendar_jitter=35), m)
        put(f'{m}.hola', derive(R[m], holiday_append=1), m)
    return [f'{m}.{c}' for c in ('cj14', 'cj35', 'hola') for m in MEMBERS]


def round7_early():
    return list(MEMBERS) + [f'{m}.{c}' for c in ('cal0', 'cj14', 'cj35', 'hola') for m in MEMBERS]


ROUNDS[1] = dict(description='Flu structure round 1 (2026-12-07): growth head, whole-signal dropout, and ILINet + lab '
                             'positivity with preliminary training histories, on masked candidate A\'s members '
                             '(parents re-trained on the same seeds), with stress views.', build=round1)
ROUNDS[2] = dict(description='Flu structure round 2 (2026-12-07): the growth head on Bq.smp.ll1.nm10 and '
                             'Ar.peak.nokinsa.nm10 and all three parents on 16 more seeds (52-67), for the paired verdict '
                             'on 24 seeds and the mixture check against masked candidate A.', build=round2,
                 seeds=list(range(52, 68)))
ROUNDS[3] = dict(description='Flu structure round 3 (2026-12-07): season context (where the season stands here, in '
                             'the 8 nearest states and nationally, from the admissions input window) on masked candidate '
                             'A\'s members and on the growth-head members; parents from round 1.', build=round3)
ROUNDS[4] = dict(description='Flu structure round 4 (2026-12-07): training without the 2022-23 season (training_window=last2) '
                             'on masked candidate A\'s members and the growth-head members; parents from rounds 1-2.', build=round4)

ROUNDS[5] = dict(description='Flu structure round 5 (2026-12-08): calendar inputs (none, holiday window only) and pre-2022 ILINet '
                             'pretraining (with and without calendar) on masked candidate A\'s members; parents from round 1.',
                 build=round5)

ROUNDS[6] = dict(description='Flu structure round 6 (2026-12-08): no calendar and holiday-window calendar on masked candidate '
                             'A\'s members, seeds 52-67, for 24-seed mixtures.', build=round6, seeds=list(range(52, 68)))

ROUNDS[7] = dict(description='Flu structure round 7 (2026-12-08): calendar date jitter (+/-14, +/-35 days, training only) and '
                             'calendar plus holiday-window columns on masked candidate A\'s members; parents from round 1.',
                 build=round7)

ROUNDS[8] = dict(description='Flu structure round 8 (2026-12-08): round 7 on seeds 52-59, queued before round 7\'s scores so the GPUs '
                             'stay busy, for 16-seed paired verdicts (parents and no-calendar members on these seeds: rounds 2 and 6).',
                 build=lambda: [f'{m}.{c}' for c in ('cj14', 'cj35', 'hola') for m in MEMBERS], seeds=list(range(52, 60)))


def round9():
    # 2022-23 early-season guard (flu-st-e07, trained on 2023-24..2025-26, seeds 44-51 paired): the calendar hurts in an early
    # season. No calendar -13.7/-10.7/-4.1% (Bq/ref.B/Ar), jitter 35 -13.8/-12.4/-11.8%, jitter 14 -6.4/-5.7/-6.7%, calendar plus
    # holiday columns +2.8/-7.2/+3.5%; in the usual-timing seasons the order reverses (round 5, 7). Round 9 fills in the trade-off:
    # jitter 21 (between 14 and 35), jitter 35 plus holiday columns (does the holiday gain on the main problem survive a blurred
    # date?), and the holiday-only calendar on the early guard (round 5 has it on main and the 2023-24 guard).
    for m in MEMBERS:
        put(f'{m}.cj21', derive(R[m], calendar_jitter=21), m)
        put(f'{m}.cj35.hola', derive(R[m], calendar_jitter=35, holiday_append=1), m)
    return [f'{m}.{c}' for c in ('cj21', 'cj35.hola') for m in MEMBERS]


ROUNDS[9] = dict(description='Flu structure round 9 (2026-12-08): calendar date jitter +/-21 days, and jitter +/-35 days with the '
                             'holiday-window columns, on masked candidate A\'s members; holiday-only calendar on the 2022-23 guard; '
                             'parents from round 1 (main, 2023-24 guard) and round 7 (2022-23 guard).', build=round9)

# Round 7+8 verdicts on 16 seeds (44-59, paired) are in protocol.json. Round 10 is queued behind round 9 before its scores so
# the GPUs stay busy overnight, for 16-seed verdicts on round 9's recipes.
ROUNDS[10] = dict(description='Flu structure round 10 (2026-12-09): round 9 on seeds 52-59, for 16-seed paired verdicts (parents: '
                              'round 2 main and 2023-24 guard, round 8 on the 2022-23 guard).',
                  build=lambda: [f'{m}.{c}' for c in ('cj21', 'cj35.hola') for m in MEMBERS], seeds=list(range(52, 60)))

# Mixtures of the three members on seeds 44-59 (2 SE from 4 blocks of 4 seeds), vs masked A: holiday columns -2.4% on the main
# problem (lower in both seasons), +1.5% on 2023-24, -3.6% on 2022-23; jitter 35 +1.3%, +6.7%, -14.8%; no calendar +4.2%, +8.6%,
# -11.4%; A plus no-calendar copies +0.6%, +3.3%, -10.3%. The two candidates (holiday columns, jitter 35) get seeds 60-67 for
# 24-seed mixtures; on the 2022-23 guard the parents and no-calendar members get them too (main and 2023-24 have them: rounds 2, 6).
ROUNDS[11] = dict(description='Flu structure round 11 (2026-12-09): calendar plus holiday columns and calendar jitter 35 on seeds '
                              '60-67, for 24-seed mixtures (parents and no-calendar members: rounds 2 and 6; on the 2022-23 guard '
                              'retrained here).',
                  build=lambda: [f'{m}.{c}' for c in ('hola', 'cj35') for m in MEMBERS], seeds=list(range(60, 68)),
                  early=lambda names: list(MEMBERS) + [f'{m}.cal0' for m in MEMBERS] + names)


def write(n):
    before = set(R)
    names = ROUNDS[n]['build']() or [k for k in R if k not in before]
    seeds = ROUNDS[n].get('seeds', SEEDS)
    for kind, extra in (('round', {}), ('guard', {'error_reference': '2025-2026'})):
        study = dict(description=ROUNDS[n]['description'] + (' Guard: 2023-24 held out, artificial reports.' if extra else ''),
                     round=n, parents={k: PARENT[k] for k in names if k in PARENT},
                     candidates={k: derive(R[k], **extra) for k in names}, seeds=seeds)
        (HERE / f'{kind}-{n:02d}.json').write_text(json.dumps(study, indent=1) + '\n')
    if n in (7, 8, 9, 10, 11):
        names = round7_early() if n < 9 else ROUNDS[n]['early'](names) if 'early' in ROUNDS[n] else names + [f'{m}.hol' for m in MEMBERS]
        study = dict(description=ROUNDS[7]['description'] + ' Early-season guard: 2022-23 held out (peak late Nov-early Dec), '
                     'trained on 2023-24 to 2025-26, artificial reports; parents and no-calendar members retrained here.',
                     round=7, parents={k: PARENT[k] for k in names if k in PARENT},
                     candidates={k: derive(R[k], error_reference='2025-2026') for k in names}, seeds=seeds)
        (HERE / f'early-{n:02d}.json').write_text(json.dumps(study, indent=1) + '\n')
    print(f'round {n}: {len(names)} recipes x {len(seeds)} seeds')


def write_finalized():
    """Diagnosis (2026-12-07): are peaks forecast ~35% too low because of preliminary inputs or because of the model's
    dynamics? The sampled members and their growth versions, trained on finalized histories and forecasting from finalized
    inputs (problems/us-flu-short-term-finalized-coverage.json: no reporting errors, no correction trees, same folds and
    score). If the peak bias persists here, the cause is dynamics, not reporting."""
    names = list(SAMPLED) + [f'{m}.growth' for m in SAMPLED]
    for n in sorted(ROUNDS):
        if n <= 1:
            ROUNDS[n]['build']()
    off = dict(history_source='finalized', forecast_view='raw', stress_views=0, error_signals='targets', reconstruction_labels=0,
               history_correction=0)
    study = dict(description='Flu structure diagnosis: finalized training histories and finalized evaluation inputs (no '
                             'reporting errors), sampled members of masked candidate A with and without the growth head.',
                 round='finalized', parents={f'{m}.growth': m for m in SAMPLED},
                 candidates={k: derive(R[k], **off) for k in names}, seeds=SEEDS)
    (HERE / 'finalized-01.json').write_text(json.dumps(study, indent=1) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'finalized':
        write_finalized()
        sys.exit()
    target = int(sys.argv[1])
    for n in sorted(ROUNDS):
        if n < target:
            ROUNDS[n]['build']()
    write(target)

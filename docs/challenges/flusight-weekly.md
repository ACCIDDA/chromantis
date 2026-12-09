# FluSight: weekly influenza admissions and ED share

CDC's [FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub) collects
weekly forecasts of two influenza targets for the 50 states, DC, Puerto Rico and the
United States: laboratory-confirmed hospital admissions (`wk inc flu hosp`, NHSN, integer
counts) and the proportion of emergency-department visits attributed to influenza
(`wk inc flu prop ed visits`, NSSP, between 0 and 1). Each forecast gives 23 quantiles
per location, target and horizon. Forecasts are due Wednesdays at 11 PM Eastern; the
reference date is the following Saturday. The 2026–27 challenge runs 7 October 2026 to
26 May 2027. Targets, formats and the published scoring rules are on
[Respiratory hub rules](../reference/hub-scoring-2026-2027.md). Season-peak targets go in
the same file and have their own page, [Season peak](flusight-peak.md).

## Status

| Item | Value |
|---|---|
| Public model | ACCIDDA-Chromantis (the 10 October file was submitted as ACCIDDA-EpiLoom and renamed on the Hub on 8 October) |
| Submitted | 10, 17, 24 and 31 October, 7, 14, 21 and 28 November, 5 and 12 December 2026 |
| Models used | 10 Oct B7; 17 Oct Bes; 24 and 31 Oct B7 refit (`b7-20261009`, 30 fits); 7 Nov Bes, trees at half strength (`bes-cs050`); 14 Nov B7 refit, trees at full strength; 21 Nov B7 refit, trees at half strength (`b7-cs050`); 28 Nov masked A (`masked-a-20261122`, 3 recipes x 80 fits), then amended by hand toward the other Hub models; 5 Dec masked A without calendar inputs, trees at half strength (`masked-a-cal0-cs050-20261202`, 3 recipes x 29 fits); 12 Dec the same, amended state by state toward the other Hub models (28 November rule) |
| Latest file | 12 December 2026, [PR 4353](https://github.com/cdcepi/FluSight-forecast-hub/pull/4353), opened 9 December |
| What we submit | 52 locations (no Puerto Rico), horizons 0–3, both targets, quantiles only |

## Current model

This section describes Bes, the model of 7 November. The models used since then (B7 on
14 and 21 November, masked A on 28 November) are described in their submission-log entries.

Bes: one neural-network recipe, `B_width256`, ten seeds (42–51), mixed with equal weight per
seed. It is a width-256 MLP that predicts 23 quantiles directly and exchanges information
with four neighbouring states. It is the `B_width256` recipe of B7 trained with stronger
artificial reporting errors, without B7's two Kinsa recipes.

**Training.** Every fit was trained on the four completed seasons 2022–23 through 2025–26,
with no season held out. The admission and ED training histories were made to look like
preliminary reports by adding artificial errors from the 2025–26 reporting process at 1.5
times their strength; the model also learns the final values of the last four history weeks.
The prediction labels are the latest finalized future flu admissions and ED shares
(September 2026 panel). Loss: the quantile loss plus 0.5 times the log-admission loss.

**Each week.** The saved fits are not retrained. They read that Wednesday's reports; the
two newest admission and ED weeks are first corrected by the correction trees saved with
each fit (the `corrected` view), at half strength: the trees' log-correction is multiplied
by 0.5 (`correction_strength` in the release, from 7 November). The architecture is described on
[Architecture](../architecture.md). B7, submitted for 10, 24 and 31 October, is described in
the 10 October entry.

## Inputs and nowcast

| Input | Bes (`B_width256`) |
|---|---|
| Histories read | 12 weeks of flu admissions and ED share |
| Correction of the newest reported weeks | Yes at issuance: saved trees at half strength. Trained on uncorrected histories with 1.5x artificial reporting errors, and also learns the final values of the last four history weeks |
| Other pathogens | No |
| Additional data (covariates) | None |
| Extra training data | None |
| Sharing across locations | Four neighbouring states |
| Other features | Calendar, population |

**Nowcast.** There is no separate nowcast model. Two things cover recent weeks. Before the
neural network runs, small gradient-boosted trees estimate the revisions to the two newest
reported admission and ED weeks; the same adjusted history then gives the forecast, so the
forecast's uncertainty does not include a range of possible revisions. The neural network
then predicts the week still unreported (Hub horizon 0) as the first of its four weeks.
At full strength, Bes's trees raise the newest admission week x1.137 and the second-newest
x1.072 (B7's: x1.099 and x1.050), while those weeks ended about x1.108 and x1.029 above their
reports in 2025-26 and are heading for about x1.08 and x1.03 in 2026-27. At half strength
they add about x1.066 and x1.035. On ED share Bes's trees add x1.041 and x1.020 at full strength
(observed about x1.03 and x1.005). Measured on 4 November:
`production/output/2026-11-04/revision-vs-trees/`.

**Kinsa** is a national influenza-like illness series from PopHIVE, with no state values, so the
same values are copied to every state and read as six summary features. A week counts only
once all seven of its days are visible. Kinsa gets no artificial reporting errors in training
and no correction at issuance. Two of B7's three recipes read it; Bes does not.

**Not used.** The data panel also holds wastewater (NWSS), insurance-claims inpatient and
outpatient shares, ILINet, clinical-laboratory positivity and FluSurv-NET; no submitted flu
model reads them. Bes reads no covariates.

## How it was chosen

- 5–7 October: B3–B7 recipe searches on the flu short-term problem, ending with the
  three-recipe B7 mixture: [B7 folds](../experiments/b7-folds-20261007/index.md),
  [B7 production](../experiments/b7-production-20261007/index.md), and
  [why B7 replaced the on-time System2 file](../experiments/submission-choice-review-20261007.md).
- 10–12 October: tree search `tree-20261010` around the B3–B7 recipes
  (`experiments/tree-20261010/protocol.json`). Its best single recipe, Bes, was submitted
  for 17 October only. There is no report page for this search yet.
- 21 and 28 October: B7 replaced Bes after Bes over-forecast the week ending 17 October;
  the reasons and the one-week scores are in the 24 and 31 October entries below.
- 4 November: Bes replaced B7 again, on the user's decision. Both were run on the same four
  Wednesday issuances (7–28 October) and scored against the Hub data of 4 November; Bes was
  better on state/DC log admissions, B7 on ED share and nationally (7 November entry).
- 4 November, later: Bes's trees were found to add more than the observed revisions; Bes was
  rerun at tree strengths 0, 0.25, 0.5 and 0.75 on the same issuances and the 0.5 version
  replaced the full-strength file before the deadline (7 November entry).
- Other flu experiments are listed on [Model runs](../experiments/index.md#flusight-weekly-influenza).

## Submission log

Newest first. Each entry states the fitted checkpoints, training seasons and treatments,
prediction labels, operational inputs, file hash and Hub PR record. The shared data pulls
of each Wednesday are on [Weekly data pulls](weekly-inputs.md).

### Reference date 12 December 2026

**Masked A without calendar inputs, trees at half strength, amended state by state with the 28 November rule**, chosen by Claude on the user's instruction of 9 December ("decide your best guess; I'm ok with some falling"). [PR 4353](https://github.com/cdcepi/FluSight-forecast-hub/pull/4353) was opened on Wednesday 9 December 2026 at 16:53 EST from branch `submit-2026-12-12` of the fork (commit `2c6a3e3d`, "ACCIDDA-Chromantis 2026-12-12", no PR description). The model metadata was not changed.

- **Model as run:** release `production/releases/masked-a-cal0-cs050-20261202.json`, unchanged from 5 December (three recipes, 29 fits each, refit without calendar inputs on 2022-23 through 2025-26, labels finalized future flu admissions and ED share), no refit, run on the 9 December reports with the correction trees at half strength. Peak targets: Peak8 (`peak-production-20261014`), unchanged. Job `production/scripts/flu-20261209.sbatch`.
- **Operational inputs:** the 9 December reports ([weekly pulls](weekly-inputs.md#operational-inputs-issuance-9-december-2026-reference-date-12-december)); panel `panel.npz` SHA256 `93ce839ee6ccfeeefea2ec490a2a16f4d37efc96a555c7bf42e1f097354e3edd`, coverage panel `253514ce...`. US admissions 21,665 for the week ending 5 December (first report); the week ending 28 November was revised from 17,955 to 19,216 (+7%). In the newest week, at the median state: admissions x1.14, wastewater x1.14, ILINet x1.22, lab positivity x1.19, flu ED share x0.955 (two weeks: x1.35).
- **Is the season peaking?** US values relative to the Thanksgiving week (1.00), week after it: admissions x1.13 this season against x1.36-1.48 in 2022-23 through 2025-26; ED share x0.94 against x0.93 (2022-23, which peaked then), 1.09, 1.19, 1.14. ED over admissions growth is 0.83, as in the three seasons that had not peaked (0.80-0.81). Read as: growth slowing, not yet a peak; the ED dip is the usual post-holiday drop.
- **Candidates, 9 December reports** (`candidates/sanity-20261209.csv`; other teams = the 20 merged files at about 16:45 EST): week-3 admissions median below week 0 in 32 states for the release as run, 45 for masked A with calendar, 36 for B7 at half strength, 14 for the other teams' median. Sum of the states at week 3 over week 0: 0.88, 0.67, 0.80 and 1.08. The release as run was in the bottom 10% of the other teams at some horizon in 20 states.
- **Amendment** (`amendment/build_flusight.py`, same rule as 28 November and as the unused 5 December amendment; other models: 23 merged and 11 open-PR files, FluSight-baseline not yet posted): where the release fell by week 3, share of rising signals > 0.6 -> the other models' median, 0.4-0.6 -> 50/50, then one more step for any location in the bottom 10%. Result: other models' median in AK, HI, IN, KY, MO, MT, NC, NY, OK, SC, TN, US, VA, WY; 50/50 in AL, AR, CA, CO, CT, DE, FL, GA, MD, MS, NJ, NV, OR, PA, RI, TX, WA; the release unchanged in the other 21 locations. The evidence uses one-week growth, so the post-holiday ED dip counts as falling; Utah's admissions (x0.26) look like incomplete reporting.
- **Forecast:** US admissions medians 25,229; 27,089; 26,994; 25,961 (release as run 24,167 to 21,511; other teams' median 25,049 to 25,414). 22 locations still fall by week 3. Peak8 gives the US a 58% chance of peaking in the week ending 12 December, again inconsistent with the weekly forecast.
- **Last week's file, scored** (`scripts/score_hub_submissions.py`, Hub data of 9 December, week 0 only, states and DC, pairwise relative WIS, lower is better): 0.741 on log admissions, rank 47 of 84 (FluSight-ensemble 0.651); US median 24,395 against 21,665 reported. On the same task, masked A with calendar would have scored 0.691 (30th) and B7 at half strength 0.650 (13th). Season to date: 0.420, rank 19 of 96 (ensemble 0.407); counts 0.507 (20th); ED share 0.574 (9th of 27).
- **File:** `production/submissions/2026-12-12/2026-12-12-ACCIDDA-Chromantis.csv`, SHA256 `eb8ff6878a92dda8f8621d9ed7061ad2e0fa96b8cd9e362b6413e515b134e477`, 12,532 rows, integer horizons. The release as run is `production/output/2026-12-09/combined-masked-a-cal0-cs050-20261202/`.
- **Record:** interval, peer and peak PDFs; `amendment/` (decision table, scripts, `2026-12-12-flusight-amended-vs-not-vs-other-models.pdf`); `candidates/`; `evidence.py`.

### Reference date 5 December 2026

**Masked A retrained without its calendar inputs, trees at half strength**, chosen on the user's decision of 2 December after every trained network forecast a turn in mid-December that this week's signals contradicted. [PR 4307](https://github.com/cdcepi/FluSight-forecast-hub/pull/4307) was opened on Wednesday 2 December 2026 at 21:06 EST from branch `submit-2026-12-05` of the fork (commit `84787cf2`, "ACCIDDA-Chromantis 2026-12-05", no PR description). Hub validation (`validate-submission`) passed. The model metadata was not changed.

- **Model.** Release `production/releases/masked-a-cal0-cs050-20261202.json`: masked A's three recipes (`Bq.smp.ll1.nm10`, `ref.B.nm10`, `Ar.peak.nokinsa.nm10`, equal mixture) with `annual_calendar=0`, so the networks no longer read the annual sine/cosine or the weeks-from-Christmas inputs. Each recipe was refit on all of 2022-23 through 2025-26, with finalized future flu admissions and ED share as labels, seeds 42-70 (29 per recipe, the seeds complete in all three; experiment `flu-s-cal0-release` in the Longleaf campaign folder `nowcast-20261113`). The correction trees ran at half strength. The peak targets are Peak8 as before (`peak-production-20261014`), which still reads the calendar.
- **Operational inputs:** the 2 December reports (root `data/operational-20261202` on Longleaf, [weekly pulls](weekly-inputs.md)). This week, wastewater, ILINet and clinical-lab positivity were pulled before the panels were built. Coverage panel `panel-coverage.npz`, SHA256 `a70fbbdcb4cd97092228d6f70363a3a057d7430318964a91bd06b493a3eda4a4`; panel `panel.npz` (Peak8, B7), SHA256 `fb9d91617c532964007a503dd95ccf970bb30de893a1ed3225e649b655bbaae8`.
  - The newest week (ending 28 November, Thanksgiving) had about 10% fewer hospitals reporting than the week before.
  - US admissions were 17,955 (+21%), and +35% per reporting hospital. Flu ED share rose in 49 of 52 locations (US +24%), US wastewater rose 41%, and ILINet and lab positivity were mostly rising through 21 November.
  - The previous week's first report (13,668) had been revised to 14,824 (+8.5%).
- **Why masked A as installed was not submitted.** Run on these reports, masked A (with calendar) forecast the week-3 admissions median (week ending 26 December) below the week-0 median in 37 locations. The median of the 45 other Hub models with complete quantiles fell in 4. 27 of masked A's falls were in states where more than 60% of the newest-week signals rose by more than 5%.
- **What was tried, all on the 2 December reports** (sanity table `production/submissions/2026-12-05/candidates/sanity-20261202.csv`).
  - **Every trained model in the library, run alone:** B7's three members, Bes, the flu-search release fits with and without masking, mixtures A and B. Each fell by week 3 in 16-40 locations. The 8 system2 members from October no longer run on the current code.
  - **Masked A retrained without 2022-23** (2023-24 through 2025-26): 33 falls. On past seasons it was 7-11% worse per recipe: 2024-25 and 2025-26 held out in turn, archived Wednesday reports, WIS of log admissions over the states and DC, seed-paired against round 19 of the flu search.
  - **Masked A with ILI pretraining:** Bq fell more; Ar fell less but was worse on past seasons in round 1. Stopped.
  - **Masked A with the trees at half strength or off:** the starting level drops, and the turn stays.
- **Cause found: the calendar inputs.** The same 240 masked A fits, run on the same reports with the trees off, forecast a steep fall when told the date was 4 October or 4 November (sum of the states at week 3 x0.56 and x0.68 of week 0). Told the true date, they turn after 19 December (x0.87). Told 30 December, they rise (x1.06). The networks learned the typical timing of the four training seasons, and this season is early. Plot: `production/submissions/2026-12-05/diagnosis/calendar-shift-us.png`.
- **Past-season cost of removing the calendar** (`flu-s-cal0-main`): main problem, 2024-25 and 2025-26 held out in turn, trained on the other seasons of 2022-23 through 2025-26, archived Wednesday reports, seeds 44-51, seed-paired against the same recipes with the calendar (round 19). WIS of log admissions over the states and DC, lower is better:
  - Bq 0.3065 vs 0.2971 (+3.2%), ref.B 0.3110 vs 0.2946 (+5.6%), Ar 0.3276 vs 0.3117 (+5.3%).
  - Almost all of the cost is in 2024-25, a late season (Bq 0.323 vs 0.300). In 2025-26 Bq and ref.B were slightly better without the calendar (0.290 vs 0.294, 0.287 vs 0.291).
  - The calendar helps when a season keeps the usual timing and fails when it is early. This choice uses 2026-27 data. It is a production decision for this week, not a model selection.
- **Forecast, 2 December reports.**
  - US admissions medians, weeks ending 5-26 December: 24,395 at week 0 and 27,270 at week 3. The other models' median is 21,433 and 25,585.
  - Sum of the states, week 3 over week 0: x1.09, against x1.23 for the other models and x0.81 for masked A.
  - 12 locations fall by week 3, 5 of them against the signals. Florida, Hawaii and Louisiana are the falls the signals support, and the other models fall there too.
  - At horizon 0 the median is above 90% of the other models in 11 fast-rising states: AZ, DC, MD, NJ, NM, NY, NC, PA, SC, TN, WV. This comes from the coverage-based correction of the Thanksgiving week.
  - In the bottom 10% at some horizon: 1 location.
  - Interval widths are 0.9-1.1 times the other models' median width (1.3 at horizon 0 for ED share).
  - Peak8 gives the US a 41% chance of peaking in the week ending 5 December, which is inconsistent with the weekly forecast.
- **Seed count** (`experiments/flu-search-20261120/seed_count_specs.py`): masked A mixtures with N seeds per recipe on the main problem, from the existing fold fits. Mean of 2024-25 and 2025-26:
  - N = 1: 0.2848; N = 8: 0.2841; N = 16: 0.2818; N = 32: 0.2810; N = 96: 0.2809.
  - 16 seeds per recipe are within noise of 96.
- **File:** `production/submissions/2026-12-05/2026-12-05-ACCIDDA-Chromantis.csv`, SHA256 `8ea94d997d011ff57e907c66e9ec79b0fc781fe398cf129614315107a46bc618`, 12,532 rows. Horizons were written as integers (last week's validation failure).
- **Record:**
  - The interval, peer and peak PDFs.
  - `candidates/`: the sanity table, the scripts and the three-line comparison per location.
  - `diagnosis/`: the calendar shift and the past-season turn bias against the FluSight-ensemble.
  - `amendment-not-submitted/`: last week's rule applied to masked A, built and not used.

### Reference date 28 November 2026

**Manually amended.** New model masked A, then a state-by-state manual amendment toward the other Hub models, a day after the deadline. [PR 4244](https://github.com/cdcepi/FluSight-forecast-hub/pull/4244) was opened on Thursday 26 November 2026 at 21:49 EST from branch `submit-2026-11-28` of the fork (commit `0f30d01c`, masked A as run). The amended file replaced it in the same PR at 23:18 EST (commit `a468c0f5`, "ACCIDDA-Chromantis 2026-11-28 (manually amended)"). That commit failed Hub validation: the horizon column was written as `0.0`, since the peak rows have no horizon. Commit `5a924cc1` (23:22 EST) rewrote the horizons as integers, with the same values. The model metadata was not changed.

- **Model (masked A), release `production/releases/masked-a-20261122.json`.** It is an equal mixture of three recipes from the flu search (`experiments/flu-search-20261120`), each with 80 fits (seeds 42-121) and no refit:
  - `Bq.smp.ll1.nm10`;
  - `ref.B.nm10`;
  - `Ar.peak.nokinsa.nm10`.

  Each fit was trained on 2022-23 through 2025-26 with finalized future flu admissions and ED share as labels, with each location's newest input week hidden with probability 0.1. The fits were trained on the coverage problem `us-flu-production-coverage`. Recipes were selected on 2023-24 through 2025-26 only.
- **Operational inputs:** the 25 November reports, tree-corrected at full strength (root `data/operational-20261125`, coverage panel `panel-coverage.npz`).
  - Delphi NHSN and NSSP, the Hub target data and Kinsa were pulled on 26 November (21:08-21:24 EST).
  - The newest admission week, ending 21 November, had 11% fewer hospitals reporting than the week before (14% in California).
  - Longleaf's environment needed epidatpy 0.7.0 (Delphi's API refuses 0.6).
- **Why it was amended.**
  - Masked A's week-3 median was below its week-0 median in 21 states, against 1 state for the median of the 71 other models.
  - Our other models did the same on these reports: B7 at half and at full correction strength in 15 states, Bes in 21, and each masked A member alone in 16-25.
  - Signals pulled the same night mostly kept rising: wastewater (NWSS), ILINet and clinical-lab positivity (the last two through 14 November), with ED share and coverage-adjusted admissions.
  - California showed a plateau (ED share down 7%, wastewater flat). Texas was mixed (wastewater flat since mid-October, lab positivity slowing, ILINet still rising).
- **Amendment rule (`production/submissions/2026-11-28/amended/build_flusight.py`).** A signal is rising if it grew by more than 5% in the newest week.
  - A state where masked A fell by week 3 and over 60% of its signals were rising got the median of the other models, quantile by quantile.
  - A state where that share was 40-60% got the 50/50 average of masked A and that median.
  - Any location whose median was in the bottom 10% of the other models (FluSight-baseline included) at any horizon then moved one more step. This was the user's request: no forecast where we are lowest.

  Result:
  - **Median of the other models:** AK, AL, CO, FL, GA, HI, ID, KY, LA, MS, MT, NV, RI, TN, UT, WY.
  - **50/50:** CA, DE, MA, ME, NE, OR, TX, WA.
  - **Masked A:** the other 28 locations, the US included.
  - The peak targets are Peak8 as before, unchanged.
- **This choice uses 2026-27 data and other teams' forecasts.** It is a one-week production decision, not a model selection.
- **Forecast (US admissions):** medians 18,841; 20,665; 22,079; 21,242 after 13,668 reported (not amended). For comparison, the median of the other models was 16,642 at week 0 and 23,694 at week 3. Sum of the states at week 3:
  - 17,880 for masked A;
  - 21,164 amended;
  - 22,534 for the other models' median.
- **File:** `production/submissions/2026-11-28/2026-11-28-ACCIDDA-Chromantis.csv`, SHA256 `ee7e83d30d16b89bcc386938bc38ed41853cfc1d308866d8e623775ffdccde77`, 12,532 rows. Masked A as run is in `superseded/` (SHA256 `702905d1...`).
- **Record:**
  - The interval and peer PDFs.
  - `amended/`: the evidence table, the per-state decisions, the stand-in median of the other models, and `2026-11-28-flusight-amended-vs-not-vs-other-models.pdf` (three lines per location).
- **Merged** by the Hub on 27 November at 07:42 EST.

### Reference date 21 November 2026

**B7 refit with its correction trees at half strength**, chosen by the user on 18 November over B7 at full strength; Bes was dropped. [PR 4140](https://github.com/cdcepi/FluSight-forecast-hub/pull/4140) was opened at 16:35 EST on 18 November from branch `submit-2026-11-21` of the fork (commit `c1e8511d`, "ACCIDDA-Chromantis 2026-11-21", no PR description), based on the Hub's `main` of that afternoon (`788b6a76`). Hub validation passed; merged at 19:13 EST the same day.

- **Weekly model:** release `production/releases/b7-cs050.json`, a copy of `b7-20261009` (the B7 three recipes, 30 fits, trained on 2022-23 through 2025-26 with the prescribed 2025-26 reporting errors, labels latest finalized future flu admissions and ED share; see the 24 October entry) with `correction_strength` 0.5. No refit: the saved fits were run on the 18 November reports, with the newest two admission and ED weeks corrected by each fit's saved trees, their log-correction halved (`corrected` view).
- **Why:** the 7 and 14 November files over-forecast as growth slowed (US admissions about 1.29 times a week in October, then 8,711, 10,112 and 11,513 first reported for the weeks ending 31 October, 7 and 14 November). The same saved fits were rerun on all seven Wednesday issuances (7 October to 18 November) with only the correction changed, and scored on every observed task (horizons 0-3, 50 states and DC) against the Hub's target data of 18 November, which is not final. Pairwise relative WIS among about 83 Hub models (FluSight-baseline = 1, lower is better), log admissions / counts / ED share:

  | Same saved fits, different correction | Whole season | 7 and 14 November files only | Median ÷ observed, 7 and 14 Nov |
  |---|---|---|---|
  | B7, trees at full strength | 0.469 / 0.540 / 0.603 | 0.684 / 0.709 / 0.706 | 1.09 |
  | B7, trees at half strength (submitted) | 0.478 / 0.540 / 0.604 | 0.658 / 0.654 / 0.700 | 1.04 |
  | Bes, trees at half strength | 0.459 / 0.593 / 0.662 | 0.806 / 0.989 / 0.983 | 1.22 |
  | Bes, no trees | 0.456 / 0.557 / 0.648 | 0.745 / 0.845 / 0.952 | 1.15 |

  Over the season the two B7 versions tie on counts and ED share, and full strength is about 2% better on log admissions (half strength was too low in October, median ÷ observed 0.86). On the last two files half strength ranks 11th of 83 on log admissions against 25th for full strength; every Bes version ranks 43rd to 71st. The 14 November week was still being revised up, which narrows half strength's lead. Our submitted files over the season scored 0.473 (14th), 0.580 (22nd) and 0.641 (10th of 26) against FluSight-ensemble's 0.471, 0.530 and 0.565; the 7 and 14 November files ranked 47th and 41st of 76 on log admissions.
- **Season-peak targets:** the same Peak8 release (`production/releases/peak-20261014.json`), run on the 18 November panel with 6,000 season paths. US peak size median 31,330 admissions (5-95%: 20,409-48,688), down from 34,589 on 14 November; most likely peak week 19 December (18%), with 12% on the week ending 21 November.
- **Operational inputs:** [18 November pulls](weekly-inputs.md#operational-inputs-issuance-18-november-2026-reference-date-21-november).
- **File:** `production/submissions/2026-11-21/2026-11-21-ACCIDDA-Chromantis.csv`, SHA256 `40930e3973426fd25b8d5223a9f9a309b979f9b2846944040019a7119b173b1d`, 12,532 rows: 9,568 weekly quantile rows (52 locations, no Puerto Rico; horizons 0-3; admissions and ED share) followed by 2,964 peak rows. US admissions medians 14,272; 15,912; 18,111; 20,001 (full strength: 14,898; 16,533; 18,674; 20,467); US ED share medians 2.87%, 3.21%, 3.51%, 3.68%. The 10 Hub models merged when it was run had a US horizon-0 median of 14,005. The week ending 21 November was first reported at 13,668. Local checks passed: no quantile crossing, integer weekly counts, correct target dates, peak-week probabilities summing to one, no duplicate tasks.
- **Record:** interval PDFs, the peer comparison and the season-peak PDF in `production/submissions/2026-11-21/` (also in `shared-pdfs/`). The full-strength alternative is in `production/output/2026-11-18/combined-b7-20261009/` (SHA256 `c680228a...`); scores in `production/output/2026-11-18/flu-scores*.txt`.

### Reference date 14 November 2026

**B7 refit, trees at full strength, submitted instead of Bes.** [PR 4090](https://github.com/cdcepi/FluSight-forecast-hub/pull/4090) was opened at 17:26 EST on Thursday 12 November from branch `submit-2026-11-14` of the fork (commit `ac4e65ff`, "ACCIDDA-Chromantis 2026-11-14", no PR description), based on the Hub's `main` (`7cf88ab9`). The Hub moved this round's deadline to Thursday for Veterans Day (added to the holiday table in `src/chromantis/dataset/build.py`, so the panel includes Thursday's data). Hub validation passed; merged at 19:34 EST the same day.

- **Weekly model:** release `production/releases/b7-20261009.json`, the B7 three recipes as in the 24 October entry (30 fits, trained on 2022-23 through 2025-26 with the prescribed 2025-26 reporting errors, labels latest finalized future flu admissions and ED share). No refit: the saved fits were run on the 11 November reports, with the newest two admission and ED weeks corrected by each fit's saved trees at full strength (`corrected` view).
- **Why:** four candidates were run on the same panel: B7, and Bes with its trees at strength 1, 0.5 and 0. The 7 November file (Bes, half strength) had overshot: 12,796 forecast at horizon 0 against 9,395 then reported, as growth slowed to about 1.10-1.15 a week. NHSN's count of hospitals reporting predicts each state's revision of the newest week (about x1.18 at 70-80% of the usual hospitals, x1.02 at 95-100%); B7's trees raised the newest week x1.105, closest to that prediction (x1.113). Every Bes version sat at the 95th-100th percentile of the Hub models. This is one week's judgement, not a scored comparison.
- **Season-peak targets:** the same Peak8 release, run on the 11 November panel. US peak size median 34,589 admissions.
- **Operational inputs:** [11 November pulls](weekly-inputs.md#operational-inputs-issuance-11-november-2026-reference-date-14-november).
- **File:** `production/submissions/2026-11-14/2026-11-14-ACCIDDA-Chromantis.csv`, SHA256 `f001e29371ea65412d2b8e36187fbefe751d501c477f78367754aa3500b43851`, 12,532 rows: 9,568 weekly quantile rows (52 locations, no Puerto Rico; horizons 0-3; admissions and ED share) followed by 2,964 peak rows. US admissions medians 13,079; 15,229; 17,934; 20,562; US ED share medians 2.73%, 3.19%, 3.63%, 3.94%. The week ending 14 November was first reported at 11,513, so horizon 0 was about 14% high.
- **Record:** interval PDFs, the peer comparison and the season-peak PDF in `production/submissions/2026-11-14/` (also in `shared-pdfs/`).

### Reference date 7 November 2026

**Bes with its correction trees at half strength, submitted instead of B7**, on the user's decisions on 4 November. [PR 4011](https://github.com/cdcepi/FluSight-forecast-hub/pull/4011) was opened at 16:58 EST from branch `submit-2026-11-07` of the fork (commit `53ca46d2`, "ACCIDDA-Chromantis 2026-11-07", no PR description), based on the Hub's `main` of that afternoon (`487bc2ae`), with Bes at full tree strength; Hub validation passed. At 17:41 EST a second commit on the same branch (`4a80ae4c`, same message) replaced the file with Bes at half tree strength, before the deadline and before any merge. The full-strength file is in `production/submissions/2026-11-07/superseded/` (SHA256 `42e15293e12ace14afa0cceac31f88f7001ff51f2f89ceaff905e5017ea2e207`).

- **Why half-strength trees:** for every issuance of 2025-26 (12 November 2025 to 31 March 2026, archived first reports) and 2026-27, the saved trees' correction was compared with how much the two newest reported weeks were later revised (sum over states and DC for admissions, median over states for ED share). Newest admission week: Bes's trees add x1.137, B7's x1.099; it ended x1.108 above its first report in 2025-26 (10 weeks later) and is at x1.072 after four weeks in 2026-27 (x1.101 at that point in 2025-26). Second-newest week: Bes x1.072, B7 x1.050, observed x1.029 in 2025-26 and x1.021 so far. The trees give nearly the same factor every week (Bes 1.13-1.18 in 2025-26) while revisions varied (1.08-1.16). The trees were fitted on seasons that include 2025-26. Bes was then rerun on the same four October issuances with the trees' log-correction multiplied by 0, 0.25, 0.5 and 0.75 (new release field `correction_strength`, no retraining) and scored as below. Pairwise relative WIS, states and DC, each version ranked alone among the 58 Hub models (20 for ED; lower is better): log admissions 0.419 (strength 1), 0.417 (0.75), 0.417 (0.5), 0.420 (0.25), 0.427 (0); counts 0.526, 0.509, 0.498, 0.493, 0.494 (all but strength 1 rank first); ED share 0.627, 0.616, 0.607, 0.599, 0.593 (ensemble 0.574). US admissions mean WIS on counts 546, 492, 451, 419, 399 (B7 409). Strength 0.5 ties for best on log admissions and brings the trees' additions to about x1.066 and x1.035, close to the observed revisions. Even without trees Bes's horizon-0 WIS (0.61 counts, 0.71 ED share, relative to the baseline) stays above the ensemble's (0.60, 0.59), so part of the excess comes from the network, which was trained on uncorrected histories and is given corrected ones. Scores and figures: `production/output/2026-11-04/bes-correction-strength/` and `bes-variants-vs-b7/`.

- **Why Bes rather than B7:** both saved models were run on the same four Wednesday issuances (7, 14, 21 and 28 October; B7 on 7 October run on 4 November, the other seven files from earlier weeks) and every task observed so far (horizons 0-3, weeks ending 10-31 October) was scored against the Hub's target data of 4 November, which is not final. Pairwise relative WIS on the 51 states and DC (FluSight-baseline = 1, lower is better), among 59 Hub models: log admissions, Bes 0.419 (rank 1) against B7 0.468 (rank 7) and FluSight-ensemble 0.473; admission counts, Bes 0.526 (rank 3) against 0.531 (rank 5), ensemble 0.548; ED share, among 21 models, Bes 0.627 (rank 7) against 0.598 (rank 4), ensemble 0.574. Bes's mean WIS divided by B7's on the same tasks was 0.91-0.99 at horizon 0 and 0.81-0.92 at horizons 1-3 on log admissions; on counts 1.04-1.36 at horizon 0 and 0.87-0.95 later; on ED share 1.08-1.34 at horizons 0-1. On US admissions B7 was better (mean log WIS 0.061 against 0.073, 10 tasks). Four issuances early in the season; later revisions of the scored weeks would favour Bes, the higher model. Figures and tables: `production/output/2026-11-04/b7-vs-bes/` (`b7-vs-bes-past-accuracy.pdf`, overlaid intervals, peer comparison, `diff/summary.md`).
- **Season-peak targets:** in the same file, see [Season peak](flusight-peak.md).
- **Weekly model:** release `production/releases/bes-cs050.json`: the 10 fits of `bes-20261010` described above (trained on 2022-23 through 2025-26 with 1.5x the prescribed 2025-26 reporting errors, labels latest finalized future flu admissions and ED share) with `correction_strength` 0.5. No refit: the saved fits were run on the 4 November reports, newest two admission and ED weeks corrected by each fit's saved trees with the log-correction halved (`corrected` view). Equal weight per seed; predictive distributions mixed.
- **Operational inputs:** [4 November pulls](weekly-inputs.md#operational-inputs-issuance-4-november-2026-reference-date-7-november).
- **Last week's file, scored:** the 31 October file (B7 refit) at horizon 0, against the first report for the week ending 31 October. US admissions median 8,183 against 8,245 observed. On the 51 state/DC tasks, its mean WIS divided by FluSight-baseline's was 0.50 on log admissions, 0.63 on counts and 0.58 on ED share (lower is better). All submitted files so far (10 October B7, 17 October Bes, 24 and 31 October B7 refit), scored on every observed task against the 4 November data: pairwise relative WIS 0.454 on log admissions (rank 3 of 58; FluSight-ensemble 0.473), 0.527 on counts (rank 3; 0.548), 0.625 on ED share (rank 6 of 20; 0.574). One-off script (WIS = twice the mean pinball loss over the 23 quantiles; pairwise ratios among models covering at least half our tasks), not the research scorer.
- **File:** `production/submissions/2026-11-07/2026-11-07-ACCIDDA-Chromantis.csv`, SHA256 `19429fb5cf37eede1bfd71ba687c35d23a3db211e397cc9d22539b4152df8cf8`, 12,532 rows: 9,568 weekly quantile rows (52 locations, no Puerto Rico; horizons 0-3; admissions and ED share) followed by 2,964 peak rows (the weekly CSV followed by the peak CSV, as for 31 October). US admissions medians: 12,796; 15,437; 18,405; 20,197 in horizon order (full-strength Bes: 13,437; 16,130; 19,084; 20,755; B7: 11,631; 13,730; 16,476; 19,553). US ED share at horizon 0: 2.45% (full strength 2.49%, B7 2.18%). At horizon 0, the US admissions median is above about 91% of the 23 merged Hub models at 17:40 EST. Local checks passed: no quantile crossing, integer weekly counts, ED at most 0.19, correct target dates, peak-week probabilities summing to one, no duplicate tasks. The export record (`.json`) describes the weekly part only.
- **Record:** interval PDFs, the peer comparison (merged Hub models only, at 17:40 EST) and the season-peak PDF with its manifest are in `production/submissions/2026-11-07/`; all PDFs of the round are also in its `shared-pdfs/`. The unsubmitted B7 file is in `production/output/2026-11-04/combined-b7/`.

### Reference date 31 October 2026

**Same B7 + Peak8 model as 24 October**, chosen over Bes on the user's decision on 28 October. [PR 3943](https://github.com/cdcepi/FluSight-forecast-hub/pull/3943) was opened at 18:26 EDT from branch `submit-2026-10-31` of the fork (commit `519b0f38`, "ACCIDDA-Chromantis 2026-10-31", no PR description), based on the Hub's `main` of that evening. Hub validation (`validate-submission`) passed; merged at 19:44 EDT on 28 October.

- **Why B7 rather than Bes:** both recipes raise the two newest admission and ED weeks with correction trees saved with each fit. Run on the four 2026-27 issuances (7-28 October), summed over states and DC, B7's trees raise the newest admission week 1.095-1.104 times and Bes's 1.131-1.141 times. Those weeks have since been revised 1.054-1.070 times after one to three weeks. In November-December 2025 (the archive holds no 2025-26 first reports before the 12 November issuance), national first reports were revised up 3-10% after one week and ended 8-16% above first report; 2026-27 first reports have been revised up 5.3-5.4% after one week. B7's correction matches that pattern; Bes's over-corrects admissions by about 4 points. B7's US week-0 median is about 1.24 times its corrected last week, close to recent observed growth (about 1.23 per week); Bes's is about 1.39 times. ED revisions (1-3% after one week) were similar in both seasons. These are four issuances with incomplete revisions, not a scored comparison. The unsubmitted Bes file is in `production/output/2026-10-28/bes-20261010/`, with `bes-vs-b7/`.
- **Season-peak targets:** in the same file, see [Season peak](flusight-peak.md).
- **Weekly model:** release `production/releases/b7-20261009.json`, the B7 three recipes as in the 24 October entry (30 fits, trained on 2022-23 through 2025-26 with the prescribed 2025-26 reporting errors, labels latest finalized future flu admissions and ED share). No refit: the saved fits were run on the 28 October reports, newest two admission and ED weeks corrected by each fit's saved trees (`corrected` view). Equal weight per recipe and per seed; predictive distributions mixed.
- **Last week's file, scored:** the 24 October file at horizon 0, against the first report for the week ending 24 October. US admissions median 6,200 against 6,006 observed. On the 51 state/DC tasks, its mean WIS divided by FluSight-baseline's was 0.66 on log admissions (rank 13 of 58 models; FluSight-ensemble 0.66) and 0.63 on counts (rank 4 of 58; ensemble 0.64). On ED share, scored on the 48 states with an observation where the baseline forecast (FluSight-baseline has no Iowa ED forecast), 0.68 (rank 10 of 17; ensemble 0.59). Lower is better. Scored with a one-off script (WIS = twice the mean pinball loss over the 23 quantiles), not the research scorer.
- **File:** `production/submissions/2026-10-31/2026-10-31-ACCIDDA-Chromantis.csv`, SHA256 `7c838548d95bdf0bedd1336eceea4bcc4f13150d30ed6a37e82b14017f98eac8`, 12,532 rows: 9,568 weekly quantile rows (52 locations, no Puerto Rico; horizons 0-3; admissions and ED share) followed by 2,964 peak rows. US admissions medians: 8,183; 9,804; 12,196; 15,270 in horizon order, at the 76th, 76th, 65th and 65th percentile of the 17 Hub models available when it was run; the US ED-share medians were above all 4 available. Local checks passed: no quantile crossing, integer weekly counts, ED at most 0.160, correct target dates, peak-week probabilities summing to one. The export record (`.json`) describes the weekly part only.
- **Record:** interval PDFs, the peer comparison (Hub clone `9a18c654`, 37 same-week models) and the season-peak PDF with its manifest are in `production/submissions/2026-10-31/`.


### Reference date 24 October 2026

**B7 refit submitted instead of Bes**, on the user's decision on 21 October. [PR 3895](https://github.com/cdcepi/FluSight-forecast-hub/pull/3895) was opened at 21:11 EDT from branch `submit-2026-10-24` of the fork (commit `d7c27a5e`, "ACCIDDA-Chromantis 2026-10-24"), based on the Hub's `main` of that evening. Hub validation (`validate-submission`) passed; merged at 21:47 EDT the same evening.

- **Why the switch:** the Bes file submitted for 17 October forecast too high. For the week ending 17 October (first report), its US admissions median was 5,762 against 4,698 observed (FluSight-ensemble: 4,831). On the 51 state/DC tasks of horizon 0, its mean WIS divided by FluSight-baseline's was 0.76 on log admissions (rank 37 of 56 models), 0.78 on counts (rank 39) and 1.21 on ED share (rank 16 of 16; lower is better). The B7 refit below, run on the same 14 October panel but not submitted, would have scored 0.70 (rank 21), 0.66 (rank 11) and 0.86 (rank 11); the FluSight-ensemble scored 0.65, 0.65 and 0.76. The B7 file submitted for 10 October, scored on its horizons 0-1, ranked 6 of 48 on log admissions (0.59, ensemble 0.58). For 24 October, Bes's US median was 7,216, the highest of 50 Hub models (peer median 5,678); the B7 refit gave 6,200 (76th percentile). This is one scored week and is noisy: over the held-out seasons of the 10 October tree search, Bes scored better than B7 (0.2895 against 0.2976 state/DC log-admission WIS). The unsubmitted Bes file for 24 October is in `production/output/2026-10-21/bes-20261010/`.
- **Season-peak targets:** in the same file, see [Season peak](flusight-peak.md).
- **Weekly model:** release `production/releases/b7-20261009.json`, the B7 three recipes (`A_blocks3`, `B5_confirmed_candidate_1`, `B_width256`, see the 10 October entry) retrained on 9 October 2026 with the current code, seeds 42-51 each, 30 fits. Same recipes, seeds, training panel and treatments as the B7 checkpoints submitted for 10 October (`b7-20261007`), which no longer load. Trained on 2022-23 through 2025-26 with no held-out season; training admission and ED histories made preliminary with the prescribed 2025-26 reporting errors; labels are latest finalized future flu admissions and ED share (September 2026 panel). No refit this week: the saved fits were run on the 21 October reports, with the newest two admission and ED weeks corrected by each fit's saved trees (`corrected` view). Equal weight per recipe and per seed; predictive distributions mixed.
- **File:** `production/submissions/2026-10-24/2026-10-24-ACCIDDA-Chromantis.csv`, SHA256 `7666f2bd5f9f6e5be75bbfa02bc8b8182902990e8aaa9452ba4963872e2b230f`, 12,532 rows: 9,568 weekly quantile rows (52 locations, no Puerto Rico; horizons 0-3; admissions and ED share) followed by 2,964 peak rows. US admissions medians: 6,200; 7,383; 9,272; 11,831 in horizon order. Local checks passed: no quantile crossing, integer counts, ED at most 0.156, correct target dates. The export record (`.json`) describes the weekly part only, so the peer comparison does not repeat the model description.
- **Record:** interval PDFs, the peer comparison (Hub clone `3b4ceeb6`, 57 same-week models including open PRs) and the season-peak PDF with its manifest are in `production/submissions/2026-10-24/`. The scoring of the 17 October files and the comparison with selected Hub models are in `production/output/2026-10-21/check-2026-10-17/` and `production/output/2026-10-21/vs-hub-models/`.


### Reference date 17 October 2026

**Bes was submitted** in [PR 3804](https://github.com/cdcepi/FluSight-forecast-hub/pull/3804), opened 14 October 2026 at 17:09 EDT from the fork's `main` (commit `62a30211`). Hub validation passed and it was merged on 14 October, with weekly targets only. That file is kept in `production/submissions/2026-10-17/superseded/`.

Season-peak targets were added to the same file on 14 October, see [Season peak](flusight-peak.md#reference-date-17-october-2026).

- **Model:** release `production/releases/bes-20261010.json`. One recipe, B_width256: a width-256 MLP with neighbouring-state exchange and 23 direct quantiles, seeds 42-51. Each fit was trained on 2022-23 through 2025-26, with no held-out season. Training admission and ED histories were made preliminary with artificial errors from the prescribed 2025-26 reporting process at 1.5x strength, plus reconstruction labels for the last 4 history weeks. No covariates. Labels: latest finalized future flu admissions and ED share (September 2026 panel). Equal weight per seed; predictive distributions mixed.
- **Why Bes replaced B7:** in the 10 October tree search (`experiments/tree-20261010/protocol.json`), on states/DC log-admission WIS, Bes scored 0.2895 against 0.2976 for the submitted B7 mixture on the same held-out seasons. It was worse than B7 in 2023-24. In the forward-only check (2024-25 forecast by models trained on 2022-23 and 2023-24 only) it scored 0.336 against 0.368. Lower is better. These are retrospective comparisons, not prospective estimates.
- **Operational inputs:** issuance 14 October 2026. Panel `data/operational-20261014/processed/panel.npz`, SHA256 `b8de0b1fd792eeab48f681d661f9feaae944de87aedaf3c28e5cec9f71d4dab9`. It was built from snapshots pulled on 14 October 2026 around 20:34 UTC (Hub target history including the 14 October release, Delphi NHSN and NSSP, PopHIVE Kinsa). Admissions and ED through the week ending 10 October matched the Hub target data exactly for every location over the last 8 weeks. The newest two admission and ED weeks were corrected by each fit's saved trees (`corrected` view).
- **Data note:** Iowa flu ED share was missing in the Hub's 30 September and 7 October releases (weeks ending 4 July to 3 October) and was filled in on 14 October. The 10 October submission therefore had no Iowa ED history for its last 14 weeks; this one does.
- **File:** `production/submissions/2026-10-17/2026-10-17-ACCIDDA-Chromantis.csv`, SHA256 `a4764eb9ad29a816330136c79902f63e2138605a0d5a52e95ca10640ed20880a`. It contains 9,568 quantile rows: horizons 0-3, 52 locations (no Puerto Rico), admissions and ED share, and no peak targets. Local checks passed: ED at most 0.25, admissions below 30% of population, no quantile crossing, integer counts, and correct target dates. The Hub's `hubValidations` was not run locally; the PR's Hub CI validates.
- **Record:** the interval PDFs and the peer comparison drawn at submission time are in `production/submissions/2026-10-17/`. Peers came from the local Hub clone at `8e6ffa74`, with 13 same-week forecasts merged; Google, CMU, UGA, UMass-flusion and NAU-vulPES had not yet submitted.
- **Not used:** B7 run on the same panel (release `b7-20261009`, the 9 October retrain on the current code) forecast lower values: US admissions median 5,049 against Bes's 5,762 at horizon 0, and 9,249 against 11,694 at horizon 3. The exact submitted B7 checkpoints (`b7-20261007`) no longer load in the current code: their saved settings include a field, `forecast_targets`, that it no longer accepts.


### Reference date 10 October 2026

**B7 was submitted and merged.** The Hub's merged CSV is byte-for-byte identical to the saved three-recipe B7 export and the local submission record. Verified on 8 October 2026 by hashing the file at the merge commit of [PR 3764](https://github.com/cdcepi/FluSight-forecast-hub/pull/3764) and the renamed file on Hub `main` after [PR 3774](https://github.com/cdcepi/FluSight-forecast-hub/pull/3774).

#### Submission history

All times below are Eastern Daylight Time.

| Time | Event |
| --- | --- |
| 7 October, 10:47:26 pm | Commit `2346eadf83ab0fcd16e6d36d5c63d2cfd4069d35` contained the on-time eight-recipe, 80-fit mixture without FluSurv, called System2 during development. |
| 7 October, 11:00 pm | Weekly submission deadline. |
| 8 October, 12:23:20 am | Commit `b1d0076ba7fd08e71ed5be8ba705e4262dbe0393`, “update submission past deadline,” replaced that CSV with the three-recipe, 30-fit B7 mixture. The user explicitly requested the replacement and commit message. |
| 8 October, 12:25:40 am | The replacement's Hub validation check failed on one check only, `submission_time` (pushed at 04:25 UTC, outside the round's window). No format or value check failed. The earlier on-time head had passed. |
| 8 October, 7:06:03 am | PR 3764 merged as `1b168879a7cc46fbd62b716be4af242caec1061b`. Inclusion in the round's Hub ensemble is a separate fact and is not established by this log. |
| 8 October, 1:09 pm | The user renamed the model on the Hub: commit `6d20dff5`, “model-rename”, moved `ACCIDDA-EpiLoom` to `ACCIDDA-Chromantis` (metadata and `model-output/ACCIDDA-Chromantis/2026-10-10-ACCIDDA-Chromantis.csv`). Only `model_name`, `model_abbr` and the name in `methods_long` changed; the CSV is unchanged (same SHA256 as below). |
| 8 October, 1:36 pm | [PR 3774](https://github.com/cdcepi/FluSight-forecast-hub/pull/3774), “rename mode ACCIDDA_EpiLoom to ACCIDDA_Chromantis”, merged. |

#### What the merged forecast contains

- Public name: **ACCIDDA-Chromantis** since 8 October (submitted as ACCIDDA-EpiLoom). `EpiLoomB7` and `System2` are local export names, not submitted models.
- Issuance: **7 October 2026**, with input context through **3 October**. Reference date: **10 October**.
- Targets: weekly incident influenza hospital admissions in counts and influenza ED visits as proportions from 0 to 1.
- Geography: 50 states, DC and native US, 52 locations total; no Puerto Rico.
- Horizons: 0–3, for weeks ending 10, 17, 24 and 31 October. No sample, peak or rate-change targets were submitted.
- Format: 23 quantiles per task, **9,568 rows** = 52 locations × 2 targets × 4 horizons × 23 quantiles.
- National admission medians: **4,133; 4,698; 5,631; 7,063**, in horizon order. These are forecasts, not observed outcomes.

#### The model that produced it

All three neural-network recipes were **retrained on the four completed seasons 2022–23, 2023–24, 2024–25 and 2025–26**, with seeds **42–51** for each recipe. There are 30 fits. Production fitting did not hold out an epidemic season.

Admission and ED training histories were artificially made preliminary using the prescribed **2025–26 reporting-error process**. Future prediction labels remained the frozen research panel's latest flu admissions and ED values, described by the research protocol as the September 2026 reference values. Artificial revisions changed inputs, not future labels. Training and epoch selection used the existing normalized native loss plus **0.5 times the log-admission loss**; ED remained on its native scale.

| Recipe identifier | Model and training treatment |
| --- | --- |
| `A_blocks3` | Width-96 sampled MLP with a three-block decoder and Kinsa. Learns future labels from artificial admission/ED histories corrected by cross-fitted trees. |
| `B5_confirmed_candidate_1` | Width-96 sampled MLP with Kinsa and historical state ILI pretraining before August 2022. Uses the corrected-history training route, with its recipe-specific realizations and uncorrected share. ILI is a pretraining source, not a live input requirement. |
| `B_width256` | Width-256 direct-quantile MLP with neighboring-location exchange and no Kinsa. Learns from artificial preliminary histories, with recent-history reconstruction labels as an auxiliary objective and latest future labels. |

For the operational forecast, the **already fitted** models were replayed on real reported inputs from the pinned 7 October panel, with their saved two-week admission/ED correction trees. This replay did not retrain the neural networks. Kinsa was retained for the two sampled recipes, assumed available and non-revising. No FluSurv or other-pathogen histories were used. Calendar inputs remained enabled; the separate calendar-jitter and 2024 reporting-lapse masking proposal was **not this submitted model**.

The predictive distributions were mixed with equal recipe weights and equal seed weights within recipes: one third per recipe and one thirtieth per fit. This was **distribution mixing**, not averaging member quantiles. The Hub received marginal quantiles; this does not establish calibrated joint epidemic trajectories.

#### Selection evidence and its scope

The final matched comparison replayed saved fold models; it did not retrain them. For evaluation on **2024–25**, both systems trained on **2022–23, 2023–24 and 2025–26**. For evaluation on **2025–26**, both trained on **2022–23 through 2024–25**. Both learned latest future admission/ED labels. B7 used artificial admission and ED revisions in training as described above; the eight-recipe System2 retained its B6 recipe-specific treatments, with ED mostly at latest values and no FluSurv member.

Both received the same archived Wednesday reports, including the existing substitutions with later values, and their own saved corrections. Scoring used identical FluSight tasks: reference dates 23 November 2024–31 May 2025 and 22 November 2025–30 May 2026, horizons 0–3. Admissions average those seasons equally; ED covers 2025–26 only. The table is for states/DC, using two seeds per recipe on both sides, not the 10-seed production fits.

| Measure with lower values better | Three-recipe B7 | Eight-recipe System2 without FluSurv |
| --- | ---: | ---: |
| WIS on log of admissions plus one | 0.2642 | 0.2737 |
| Admission-count WIS | 62.14 | 59.59 |
| ED-proportion WIS | 0.005041 | 0.005090 |

B7 traded approximately **3.5% lower log-admission WIS for 4.3% higher admission-count WIS**, with similar ED accuracy. That supported choosing it when season-long state log-admission accuracy was the priority. It does not quantify the expected benefit of the October 10 forecast. The comparison omitted October and early November, reused seasons for selection, and used 2025–26 reporting errors to construct B7's correction even when evaluating that season. The 2024–25 epidemic fold also used later-season training. These are exploratory, exchangeable-season comparisons, not an untouched prospective accuracy estimate.

#### Exact artifacts and outstanding discrepancies

Both 10 October files have their interval PDFs (`*-flu-hospital-admissions-forecast-intervals-50-80-95.pdf`, `*-flu-ED-visit-share-forecast-intervals-50-80-95.pdf`) and peer comparison (`*-flu-forecast-medians-vs-hub-models.pdf`, peers merged by the Hub's 7 October 22:46 EDT commit `f66ce884`) in `production/submissions/2026-10-10/` and its `superseded/` folder. They were redrawn on 9 October 2026 from that same local Hub clone, which had not been updated since the submissions; the System2 file's interval PDFs had not been kept at the time.

Local copies were renamed from `ACCIDDA-EpiLoom` to `ACCIDDA-Chromantis` on 14 October 2026; the file contents did not change. The [merged Hub CSV](https://github.com/cdcepi/FluSight-forecast-hub/blob/1b168879a7cc46fbd62b716be4af242caec1061b/model-output/ACCIDDA-EpiLoom/2026-10-10-ACCIDDA-EpiLoom.csv), the renamed [`2026-10-10-ACCIDDA-Chromantis.csv`](https://github.com/cdcepi/FluSight-forecast-hub/blob/main/model-output/ACCIDDA-Chromantis/2026-10-10-ACCIDDA-Chromantis.csv) on Hub `main`, `production/submissions/2026-10-10/2026-10-10-ACCIDDA-Chromantis.csv`, and `output/b7/submission-20261007/2026-10-10-ACCIDDA-EpiLoomB7.csv` share SHA256:

```text
cdee271c326437b81049daed50c453d8b5210ebffa9690d8d593b39e06cf607a
```

The operational panel SHA256 is `68962ec56c8246469bb71c416f9e2abc593d7b68469dd5f4817caf71743029cc`. The export manifest records all 30 forecast sources and their hashes in `output/b7/submission-20261007/2026-10-10-ACCIDDA-EpiLoomB7.json`. Re-exporting those forecasts with the current code (`chromantis.production`, 8 October) reproduces the submitted CSV byte for byte. The production training design is `docs/experiments/b7-production-20261007/design.json`.

The superseded on-time CSV is `production/submissions/2026-10-10/superseded/2026-10-10-ACCIDDA-Chromantis.csv` (as submitted on time), SHA256 `b68b34228bbd4feee5d03fe7ac1e3703f379d4c0dd9cc636f8584b3c7e5f7a70`.

The Hub metadata (`ACCIDDA-Chromantis.yml`) still describes two recipes, five seeds per recipe and averaged quantiles, which matches neither submitted version (B7: three recipes, ten seeds, mixed distributions). Its `ensemble_of_models: false` was set at the user's request at 10:13 pm on 7 October (commit `e8d8ec1d`, “fix ensemble”), when the submission was thought to be a seed ensemble of one recipe; a multi-recipe mixture may need `true`. The B7 export manifest also still says `published: false`, reflecting its pre-publication export state. The B7 release is `production/releases/b7-20261007.json` (all 30 checkpoints with the SHA256 of each `model.pt`, matching the hashes recorded when the forecast was made); the on-time System2 file can be regenerated from `production/releases/system2-20261007.json` (the 80 submitted checkpoints). Decision on 8 October 2026: defer Hub metadata changes until the recipe is settled. The log preserves the methods actually used for each issuance even when later submissions use a different recipe. This log records the actual merged model without changing Hub metadata or launching another submission.

Scientific sources: [production fit](../experiments/b7-production-20261007/index.md), [matched comparison](../experiments/b7-folds-20261007/vs-system2/index.md), [submission decision review](../experiments/submission-choice-review-20261007.md).

The production-fit page reports a second, larger comparison (55 weeks, real reports): B7 state/DC log-admission WIS 4% lower than System2, counts even, ED 2% worse. The table above (two seeds per recipe, both systems) shows ED 1% better for B7. The two comparisons differ in seeds and support; neither is a prospective estimate. The earlier production-fit report uses “submitted” for the then-current System2 file; the chronology above resolves that ambiguity.

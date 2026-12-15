# BDBV Modeling Hub (Ebola)

The [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub) collects nowcasts
and short-term forecasts of the 2026 Bundibugyo virus (Ebola) outbreak in the Democratic
Republic of the Congo. It is run by Insight Net centres (ACCIDDA and epiEngage), the School
of Public Health of the University of Kinshasa and the INSP. The current round's target is
`wk inc confirmed cases`: confirmed cases by week of symptom onset (Sunday to Saturday), for
the country, its 26 provinces and 519 health zones. Recent weeks are incomplete when the data
are released, so each file covers already elapsed weeks (nowcasts) and future weeks. A file
may cover any week from the start of the outbreak to three weeks after the reference date,
with 100 sample trajectories per location. The reference date is the Saturday ending the week
of submission; files are accepted Sunday to Tuesday of that week. The Hub's first round,
on total outbreak size, is closed; no Chromantis pull request was found for it. The Hub README does not state
a scoring rule.

## Status

| Item | Value |
|---|---|
| Public model | ACCIDDA-Chromantis |
| Submitted | 31 October, 7, 14 (and a resubmission), 21 and 28 November, 5, 12 (file replaced the same day) and 19 December 2026 |
| Current model | Nowcast mixing province trends fitted to the Hub and the INSP situation reports with a release-pair model, then three neural recipes × four seeds (12 fits) trained with artificial nowcast noise |
| Latest file | 19 December 2026, [PR 208](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/208), opened 15 December |
| What we submit | 78 locations (country, 8 provinces, the 69 health zones with at least one reported case), the five newest onset weeks (nowcast) and four weeks ahead, 100 trajectories, with `forecast_date` |

## Current model

**Nowcast.** The five newest onset weeks are still filling in. Half of the 100 seeded draws come
from each of two models; both run on cases with an observed onset date, add the cases the Hub gave
an imputed onset unchanged, plus 14% of the cases still to come for those reported without onset
date, and make provinces and the country the sums of their health zones.

- *Release-pair model* (`scripts/ebola_nowcast.py`). For each health zone, the cases still to be
  added are drawn release step by release step from a negative-binomial model, so zones reporting
  zero can gain cases. The share added per release at each lag (weeks since the onset week ended)
  is the geometric mean over the two latest pairs of consecutive Hub releases (every pair since
  9 October until 17 November); the zone weights and dispersion are fitted to the latest pair.
- *Province trends with the situation reports* (`scripts/ebola_sitrep_nowcast.py`, from the 12 December
  replacement file). For each province with at least 20 Hub cases in the last 35 days (Ituri,
  Nord-Kivu, Haut-Uélé, Tshopo), final daily onsets over those 35 days follow a log-linear trend,
  fitted by maximum likelihood to two things at once: the Hub's counts by onset day at the release
  (negative binomial, scaled by the province's delay completeness, shifted by the Hub's entry lag),
  and the confirmed cases the INSP daily situation reports (`scripts/insp_sitreps.py`, provincial
  cumulative counts) add in each of the last four weeks, up to the last report posted by the forecast
  date (the trend's onsets spread by the delay distribution). A scale factor, the ratio of report
  counts to Hub-implied counts over the four weeks before (0.8–1.4 so far), puts the reports on the
  Hub's scale. The Hub's entry lag (days the Hub runs behind the reports) is fitted per province and
  release on a 0–10 day grid; Ituri came out 0–1.5 days, Nord-Kivu 1–4. Draws as below; the province's
  cases still to come are shared over its health zones with the release-pair zone weights. Provinces
  with fewer cases keep the daily-delay completeness. It replaced the national daily-delay model:
- *Daily-delay model* (`scripts/ebola_daily_nowcast.py`, 24 November to the first 12 December file). The onset-to-report
  delay in days is estimated from the Hub's case-level delay file (`auxiliary-data/weekly-reporting-delays-by-province*.csv`,
  as it stood at the release), corrected for recent onset days only showing their short delays,
  over the onset weeks of the last 8 weeks. A case reported on the cutoff day is often not yet in
  the release, so completeness is shifted by an entry lag of about one day, fitted on earlier
  release pairs. Each day's final count is drawn from its posterior under a log-linear trend of
  the last 35 days of daily counts, so the newest days, with few cases and low completeness, are
  pulled toward the trend. The national cases still to come are shared over health zones with the
  release-pair model's zone weights.

**Forecast.** Three recipes, four seeds each (42–45), selected by the five-window rescoring
below. All read the last six weeks of square-root case counts and sample joint four-week
trajectories:

- `top035_r020_child09`: pools locations, no outbreak-total input.
- `top004_r026_child20`: pools locations, with outbreak-total summaries.
- `top045_r017_child03`: no pooling across locations, outbreak-total growth input.

**Training.** Each fit is trained on weekly cases from the 2014–15 West Africa outbreak, the
2018–20 Kivu outbreak and BDBV weeks up to five weeks before the last data week (through
17 October 2026 for the 28 November file), at their latest values, with no held-out window. The
prediction labels are the cases 1–4 weeks ahead. From the 14 November resubmission, the last five
history weeks of every training episode are perturbed the way a nowcast error would
(`scripts/ebola_noise.py`, strength 0.5); labels are never changed.

**Trajectories.** Trajectory i is nowcast draw i followed by the forecast that fit
(i mod 12) sampled from that draw, so all fits contribute equally. Future weeks are
reconciled top-down in each trajectory: the national value is kept, provinces are scaled to
sum to it and health zones to their province. The code is `scripts/ebola_project.py`.

## Inputs and nowcast

| Input | `top035_r020_child09` | `top004_r026_child20` | `top045_r017_child03` |
|---|---|---|---|
| Histories read | 6 weeks of square-root case counts | 6 weeks of square-root case counts | 6 weeks of square-root case counts |
| Correction of the newest reported weeks | Reads each nowcast draw | Reads each nowcast draw | Reads each nowcast draw |
| Other pathogens | No | No | No |
| Additional data (covariates) | None | Outbreak-total cases, as summary features | Outbreak-total cases, as recent growth features |
| Extra training data | West Africa 2014–15 and Kivu 2018–20 outbreaks | The same | The same |
| Training-input treatment | Artificial nowcast noise on the last five weeks, strength 0.5 | The same | The same |
| Sharing across locations | Pooled across locations | Pooled across locations | None |
| Other features | No calendar or population | No calendar or population | No calendar or population, no recent-dynamics features |

**Nowcast.** This is the one challenge with a separate nowcast model, because recent onset
weeks are incomplete and the Hub asks for those weeks as well as future ones. The nowcast
described above fills the five newest onset weeks, and those filled weeks are both submitted as
the nowcast and read by the neural models. Training stops five weeks before the last data week
because later weeks are still growing.

**Not used.** The panel also holds each location's parent-area (province or country) cases;
no submitted recipe reads them.

## How it was chosen

Tree search `ebola-20261026` (`experiments/ebola-20261026/`, problems
`ebola-bdbv-screen` and `ebola-bdbv-confirm`): recipes trained on the West Africa, Kivu and
BDBV weeks before each scoring window and scored on BDBV 6 June–18 July and 25 July–29 August
2026, horizons 1–4, mean WIS over BDBV locations on the natural scale (lower is better).
The leaders were then rescored on five windows (problem `ebola-multi-outbreak`): West Africa
January–June 2015, Kivu March–August 2019 and BDBV June, August and September 2026. The
rescoring rank is `experiments/ebola-20261026/rescore-multi-rank.csv` on Longleaf. Until 27
October a single recipe (`r027_child12`) was used; the rescoring favoured the three-recipe
ensemble. There is no report page for this search yet.

## Running a round

**Hub clone.** The Ebola scripts read the Hub from `production/hubs/BDBV-Modeling-Hub` (until
24 November 2026 it was `../hubs/BDBV-Modeling-Hub`, outside this repository). Unlike the other
Hubs it is one full clone with two remotes: `origin` = `InsightNet-US/BDBV-Modeling-Hub` (target data, other teams' files) and `fork`
= `jcblemai/BDBV-Modeling-Hub` (our submission branches `ACCIDDA-Chromantis-<reference date>`).
On a new machine:

```bash
git clone https://github.com/InsightNet-US/BDBV-Modeling-Hub.git production/hubs/BDBV-Modeling-Hub
git -C production/hubs/BDBV-Modeling-Hub remote add fork https://github.com/jcblemai/BDBV-Modeling-Hub.git
```

Longleaf has the same clone in its checkout (`tapestry-all/tapestry/production/hubs/BDBV-Modeling-Hub`,
from 24 November 2026). Round folders until 28 November (`tapestry-all/ebola-<date>/hub/`) hold a
copy of the Hub's `target-data/` and `auxiliary-data/`, passed with `--hub hub`; step 4 still does this
so a round folder keeps the release it was run on.

**Steps.** The Hub posts a release on Sunday or Monday; files are accepted Sunday to Tuesday.

1. `git -C production/hubs/BDBV-Modeling-Hub pull` on `main`.
2. In `scripts/ebola_project.py` set the defaults `RELEASE` (the release's `as_of`) and `FORECAST_DATE` (the
   day the PR will be opened, checked by the Hub); the reference date, last data week, training cutoff and
   incomplete weeks follow from the release. Set the default output folder in `scripts/ebola_fit.sbatch`.
3. `PYTHONPATH=src .venv/bin/python scripts/build_ebola.py` rebuilds `data/ebola/panel.npz`;
   `.venv/bin/python scripts/insp_sitreps.py download` then `parse` brings `data/ebola/insp-sitreps.csv`
   up to the latest posted situation report (the nowcast uses those uploaded by the end of `FORECAST_DATE`).
4. Copy `src scripts problems datasets`, `data/ebola/{panel.npz,locations.csv,manifest.json,insp-sitreps.csv}` and the
   Hub's `target-data auxiliary-data` (into `hub/`) to a new Longleaf folder `tapestry-all/ebola-<date>`,
   with `.venv` linked to `covid-20261030/.venv`.
5. One array per recipe, four seeds each (a seed takes 0.5-3 minutes):
   `RECIPE=<recipe> sbatch --export=ALL --array=0-3 scripts/ebola_fit.sbatch` for the three recipes. When
   the jlessler GPUs are taken, add `--partition=l40-gpu --qos=gpu_access --time=01:00:00`.
6. Merge on Longleaf, not on the laptop: the nowcast is recomputed at merge and must give the same
   draws the fits sampled from (the laptop's came out one case different on 23 November).
   `PYTHONPATH=src .venv/bin/python scripts/ebola_project.py merge --out data/ebola/ensemble-<date> --hub hub`,
   then copy the folder back to `data/ebola/`.
7. `scripts/plot_ebola_projection.py data/ebola/ensemble-<date>` draws the national figure and
   every location, with other teams' medians on the Hub's `main` for the same round.
8. Branch `ACCIDDA-Chromantis-<reference date>` from the Hub's `main`, add the file under
   `model-output/ACCIDDA-Chromantis/`, commit "ACCIDDA-Chromantis forecast for <reference date>",
   push to `fork`, open the PR with that title and no body. Then commit here and run
   `scripts/sync_longleaf.sh`.

Past rounds are scored with `scripts/score_ebola_hub.py` (every Hub file against the latest
release) and `scripts/plot_ebola_performance.py data/ebola/hub-scores-<release>.csv`.

## Submission log

Newest first.

### Reference date 19 December 2026

[PR 208](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/208) was opened on 15 December 2026 at
18:02 UTC (19:02 in Kinshasa, last day of the window) from branch `ACCIDDA-Chromantis-2026-12-19` of
`jcblemai/BDBV-Modeling-Hub` (commit `34ceeba`), based on the Hub's `main` at `f39f710`, with
`forecast_date` 2026-12-15.

- **Model:** the same three recipes × four seeds (42–45), retrained with nowcast noise 0.5 on West Africa
  2014–15, Kivu 2018–20 and BDBV weeks through 7 November 2026, latest values, labels 1–4 weeks ahead.
  Nowcast as in the 12 December replacement file: half the draws from the province trends fitted to the
  Hub and the INSP situation reports, half from the release-pair model. Fitted on `l40-gpu` (jlessler GPUs
  busy with the flu search), jobs 13343027–29, from
  `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261219`, merged there.
- **Operational inputs:** Hub release of 13 December, last data week ending 12 December, weeks from 28
  November treated as incomplete. Panel SHA256
  `61c703f56e4ca82c8560f938e95b8194e617a508924d18c8b79fca1effeb6c8b`. Situation reports through report
  213 (reporting day 13 December, posted 15 December).
- **Panel fix:** `scripts/build_ebola.py` chose the locations with cases after hiding the newest three
  weeks, which dropped Walikale (CD-NK-34), whose only case is in the week ending 5 December. It now
  counts cases before hiding them. Poko (CD-BU-09) is also new; CD-HU-09 no longer has any case in the
  release and left the file.
- **The release:** it added 272 cases to the week ending 5 December (now 389) and 78 to the week ending 28
  November (440); the newest week is at 108; 27 zone-weeks went down by 33 cases in all. The situation
  reports of the four main provinces added 441, 454, 480, 474 and 437 cases in the five weeks to 13
  December: Ituri falling (227 to 153), Nord-Kivu rising (169 to 272), Haut-Uélé falling (35 to 11).
- **File:** `data/ebola/ensemble-2026-12-19/hub/model-output/ACCIDDA-Chromantis/2026-12-19-ACCIDDA-Chromantis.csv`,
  SHA256 `a662a9dae3ffd2023225d4461457ccadeba9d33e9136a72021625020c08afa32`, 70,200 sample rows
  (100 × 78 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
- **This forecast (country):** nowcast medians 501, 520, 472, 501 and 454 for the weeks ending 14 November
  to 12 December; forecast medians for 19 December to 9 January 430, 416, 408 and 399; 5–95% for 19
  December 298–634. The lowest of the teams posted on the submission day (440–584). Nord-Kivu forecast
  medians 239–234, below the 272 confirmed cases its situation reports added in the last week; Ituri
  170–156; Haut-Uélé 12–8.
- **Last round's check:** the 12 December file scored on the 13 December release, its nowcast weeks (7
  November to 5 December, the two newest still growing; mean WIS, 23 sample quantiles, natural scale,
  lower is better, each team on the location-weeks both submitted): best of all teams at every level.
  Country 11.3 (next seabbs-renewal 15.2), provinces 2.10 (seabbs-renewal 2.75), health zones 0.57
  against 0.65 for NAU-EpiPathsty on 320 shared zone-weeks.
- **All rounds so far** (weeks at least two weeks old; `data/ebola/hub-scores-2026-12-13.csv`, figures in
  `data/ebola/performance-2026-12-13/`): health-zone nowcasts 0.80 over 2,262 zone-weeks, better than
  every team; health-zone forecasts 2.50 over 925, better than most teams, 1.05× seabbs-renewal and 1.11×
  the baseline; national nowcasts 24.4 over 34 weeks, mid-pack; national forecasts 80.7 over 14 weeks,
  2.2–2.6× ACCIDDA-insightcast, MOBS-GLEAM and the baseline, mostly from the 7 November file (too high)
  and the 31 October and 21 November files (too low); the 28 November file scored 26.0.

### Reference date 12 December 2026

[PR 181](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/181) was opened on 7 December 2026 at
17:38 UTC from branch `ACCIDDA-Chromantis-2026-12-12` of `jcblemai/BDBV-Modeling-Hub`, based on the
Hub's `main` at `61f4353`, with `forecast_date` 2026-12-07. The first file (commit `27c6dc1`) used the
nowcast of 5 December; it was replaced at 19:53 UTC the same day (commit `e4db00e`, 20:53 in Kinshasa)
by the same 12 fits run from the new situation-report nowcast. Hub validation passed on both commits;
merged on 8 December at 00:39 UTC.

- **Model of the replacement file:** the same three recipes × four seeds (42–45), retrained with
  nowcast noise 0.5 on West Africa 2014–15, Kivu 2018–20 and BDBV weeks through 31 October 2026,
  latest values, labels 1–4 weeks ahead. The only change from the first file is the nowcast the fits
  sample from and that is submitted for the weeks ending 7 November to 5 December: half the draws from
  the province trends fitted to the Hub and the INSP situation reports (above), half from the
  release-pair model, instead of half national daily-delay trend, half release-pair. Fitted on the
  `l40-gpu` partition (jlessler GPUs busy with the flu search): first file jobs 12228899–12228901, replacement 12247025–12247027,
  from `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261212`, merged there.
- **Operational inputs:** Hub release of 6 December (Hub `main` at `61f4353`), last data week ending
  5 December. `BDBV_INCOMPLETE_FROM` 21 November. Panel SHA256
  `825d63621474abc49be30154046396128c3a25d0c612c7b9b292f2aa87420bc2`, 68 health zones (new: CD-NK-01
  Alimbongo). Situation reports through report 205 (reporting day 5 December, posted 7 December).
- **The release:** it added 503 cases (287–696 in earlier release pairs): 213, 78, 15 and 13 to the
  weeks 1, 2, 3 and 4 weeks old, the newest week at 117 (68–150 before); 8 zone-weeks went down by 8
  cases in all. National counts for the weeks ending 31 October to 21 November are 488, 458, 482 and
  485: flat. The situation reports agree nationally (440–510 newly confirmed per reporting week,
  positivity 11–13%) and show Ituri falling (279 to 171 a week since mid-October) and Nord-Kivu rising
  (153 to 253).
- **Files:** first `data/ebola/ensemble-2026-12-12/hub/model-output/ACCIDDA-Chromantis/2026-12-12-ACCIDDA-Chromantis.csv`,
  SHA256 `8c8ab555bbc07cb36b015dca6f9358edf3d1b58b3ba6a8da133a18d0357c1cff`; replacement
  `data/ebola/ensemble-2026-12-12-sitrep/hub/model-output/ACCIDDA-Chromantis/2026-12-12-ACCIDDA-Chromantis.csv`,
  SHA256 `b27bb7c8c931ea014af37ea1e12ce9abee1e4c4be208593dc1cd9348aa0116a3`. Each 69,300 sample rows
  (100 × 77 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
  Comparison of the two on every location: `data/ebola/compare-2026-12-12-sitrep.pdf`.
- **This forecast (country, replacement file):** nowcast medians 460, 493, 516, 463 and 448 for the
  weeks ending 7 November to 5 December (first file 460, 493, 515, 460, 420); forecast medians for
  12 December to 2 January 456, 437, 426 and 416 (first file 428, 408, 396, 386); 5–95% for 12 December
  300–652 in both. Nord-Kivu forecast medians 205–188 (first file 188–166), Ituri unchanged (206–178).
- **Why the nowcast was replaced** (`scripts/ebola_sitrep_nowcast.py`, `data/ebola/sitrep-nowcast-backtest/`):
  each nowcast version was refitted at each Hub release from 24 October to 29 November, using only the
  Hub data of that release and the situation reports uploaded before its forecast date (release + 2
  days), and its five newest onset weeks were scored against the 6 December release (mean WIS, 23
  sample quantiles, natural scale, lower is better), on the 29 weeks ending by 22 November. The
  submitted mix (national daily-delay trend + release-pair) scored 23.4 national, 3.89 province, 0.787
  health zone; the new mix 19.9, 3.58 and 0.768, with the same 90% coverage (76% national). Province
  trends from the Hub alone were worse (28.5 national); adding the reports with the Hub's entry lag
  fixed from past release pairs brought it to 24.3; fitting the entry lag to the reports gave the gain.
  The gain comes mostly from the 24 October and 8 November releases (national 20 against 27, 11 against
  25); on the other four the two are within 3. Ten versions were compared on this one backtest and the
  best kept, so the gain is likely overstated. Effect on forecasts, estimated by rescaling the four
  past files with scoreable forecast weeks (31 October to 21 November) by the ratio of each nowcast's
  newest week to what was submitted, scored on the 6 December release: national forecast WIS 63
  with the new nowcast, 76 with the old mix, 50 with an exact newest week (80 province-weeks: 11.0,
  11.6, 8.8; 660 zone-weeks: 2.40, 2.46, 2.29). Still to do: rerun those past rounds end to end with
  both nowcasts.
- **Tried and dropped:** a forecast variant that removed the national trend of the 12 fits' forecast
  weeks (keeping their spread and province split). It flattened the national forecast by hand rather
  than through a tested change; `data/ebola/compare-2026-12-12-trend.pdf` keeps the comparison, the
  code was removed (`38d3fb8`).
- **Scoring bug fixed:** the Ebola scoring and plotting scripts read Hub dates with `dayfirst=True`,
  so 2026-11-07 became 11 July and was scored against July's count, and the weeks ending 3 October and
  5 December were dropped. They now read ISO dates. Every score in this log from the 21 November entry
  on (the "last round's check" and "all rounds so far" items) is wrong in those weeks; the corrected
  scores are below.
- **Last round's check:** the 5 December file scored on the 6 December release, its nowcast weeks:
  health zones 0.52, against 0.69–0.96 for every other team on the same zone-weeks (best); national
  41.5, eighth of 13, from the week ending 28 November (median 563, 362 reported one week later and
  still growing).
- **All rounds so far** (`scripts/score_ebola_hub.py` on the 6 December release, weeks at least two
  weeks old, compared with each team on the location-weeks both submitted; `data/ebola/hub-scores-2026-12-06.csv`,
  figures in `data/ebola/performance-2026-12-06/`): health-zone nowcasts 0.81 over 1,923 zone-weeks,
  better than every team (ours 0.79–0.93 of theirs); health-zone forecasts 2.51 over 660 zone-weeks,
  0.73–0.82 of OHTJHU-BM, ACCIDDA-insightcast and seabbs-rwnowcast, 1.07–1.10 of seabbs-renewal and the
  baseline; national nowcasts 24.2 over 29 weeks, mid-pack; national forecasts 82.4 over 10 weeks,
  2.4–2.8× ACCIDDA-insightcast, MOBS-GLEAM and the baseline. With an exact newest nowcast week
  (past files rescaled), national forecast WIS would have been 49.7: the newest week explains about
  40% of the national forecast error, the forecast models' drift the rest.

### Reference date 5 December 2026

[PR 171](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/171) was opened on 1 December 2026 at
22:00 UTC (23:00 in Kinshasa, last day of the window) from branch `ACCIDDA-Chromantis-2026-12-05` of
`jcblemai/BDBV-Modeling-Hub` (commit `092561f`), based on the Hub's `main` at `04703df`, with
`forecast_date` 2026-12-01. Hub validation passed; merged on 1 December at 22:04 UTC.

- **Model:** no code change, only the round dates. The same three recipes × four seeds (42–45),
  retrained with nowcast noise 0.5 on West Africa 2014–15, Kivu 2018–20 and BDBV weeks through
  24 October 2026, latest values, labels 1–4 weeks ahead. Nowcast half daily-delay, half release-pair
  draws, as on 28 November. Fitted on the jlessler GPUs (jobs 11556804–06) from
  `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261205`, merged there.
- **Operational inputs:** Hub release of 29 November. The Hub's first commit of it (`3ce22e9`,
  30 November) held only the auxiliary data; the target counts came in `0568ae5` on 1 December, and
  this run used both (Hub `main` at `04703df`). `BDBV_INCOMPLETE_FROM` 14 November. Panel SHA256
  `ec6096e5aabf4b29faefaee7951a012b2809d9ca7813a5f5131c86a9bfc81694`. Nowcast for the weeks ending
  31 October to 28 November.
- **The release:** nothing unusual. It added 599 cases (287–650 in earlier release pairs), 106, 27
  and 16 to the weeks 1, 2 and 3 weeks old, the newest week at 149 (68–150 before); 5 zone-weeks went
  down by 5 cases in all; no new health zone. Largest single change: CD-NK-03 +56 for the week ending
  21 November. National counts for the weeks ending 31 October to 14 November are 484, 445 and 467:
  the 15 November dip was reporting.
- **File:** `data/ebola/ensemble-2026-12-05/hub/model-output/ACCIDDA-Chromantis/2026-12-05-ACCIDDA-Chromantis.csv`,
  SHA256 `d68e71efbdc718525bc795f9bfc3149a5a2cc69f3f422abc18ef2d4134dc2c9b`, 68,400 sample rows
  (100 × 76 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
- **This forecast (country):** reported 484, 445, 467, 407 and 149 for the weeks ending 31 October to
  28 November; nowcast medians 485, 459, 510, 544 and 563. Forecast medians for 5 to 26 December 530,
  532, 526 and 514; 5–95% for 5 December 329–757. On the submission day OHTJHU-BM was nearly the
  same (532–546), MOBS-GLEAM 500–512, ACCIDDA-insightcast 540–576, UQPSU-SEIHRD_CTMC 416–454,
  pedro-zonemix 584–665, NTUCPH-LLM 690–715, the baseline flat at 361.
- **Last round's check:** the 28 November file scored against the 29 November release on its nowcast
  weeks ending 24 October to 21 November (mean WIS, 23 sample quantiles, natural scale, lower is
  better; the week ending 21 November is one week old and will still grow). National medians 530,
  481, 456, 470 and 457 against 539, 484, 445, 467 and 407, all inside the 90% interval; WIS 10.7,
  best of 11 files (seabbs-rwnowcast 11.9, OHTJHU-BM 14.9, MOBS-GLEAM 17.3, ACCIDDA-insightcast 30.7).
  Health zones 0.48 on 335 zone-weeks, against 0.70–0.82 for NAU-EpiPathsty, ACCIDDA-insightcast,
  OHTJHU-BM and both seabbs models on the same zone-weeks.
- **All rounds so far** (`scripts/score_ebola_hub.py` on the 29 November release, weeks at least two
  weeks old, latest file per team and round, each team compared with us on the location-weeks both
  submitted; `data/ebola/hub-scores-2026-11-29.csv`, figures in `data/ebola/performance-2026-11-29/`):
  health-zone nowcasts our WIS 0.82 over 1,588 zone-weeks, better than every team on shared weeks
  (ours 0.64–0.96 of theirs); health-zone forecasts 2.44 over 396 zone-weeks, level with the baseline
  and seabbs-renewal, 20–30% better than OHTJHU-BM, ACCIDDA-insightcast and seabbs-rwnowcast, 90%
  intervals covering 97.5%; national nowcasts 24.9 over 24 weeks, level with OHTJHU-BM, 1.3× ACCIDDA-insightcast;
  national forecasts only 6 weeks scorable, 80.8 against 29–46 for MOBS-GLEAM, ACCIDDA-insightcast and
  OHTJHU-BM, from the 7 November nowcast overshoot (forecast 647–686, observed 445–467) and the
  31 October file being low (363–392, observed 445–484).

### Reference date 28 November 2026

[PR 150](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/150) was opened on 24 November 2026 at
16:25 UTC from branch `ACCIDDA-Chromantis-2026-11-28` of `jcblemai/BDBV-Modeling-Hub` (commit `dbc7a0c`),
based on the Hub's `main` at `4eace09`, with `forecast_date` 2026-11-24. Hub validation passed; merged on 24 November at 18:55 UTC.

- **Model:** new nowcast, half daily-delay and half release-pair draws (see Current model). The
  same three recipes × four seeds (42–45), retrained with nowcast noise 0.5 on West Africa
  2014–15, Kivu 2018–20 and BDBV weeks through 17 October 2026, latest values, labels 1–4 weeks
  ahead. Fitted on the jlessler GPUs (jobs 10519859–61) from
  `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261128`. Code: commit `4145705`.
- **Operational inputs:** Hub release of 22 November (Hub commit `b0722b6`), panel with BDBV weeks
  ending 14 February to 21 November (10,909 cases; 67 health zones, Watsa CD-HU-13 in Haut Uele
  reporting for the first time, 8 provinces), `BDBV_INCOMPLETE_FROM` 7 November, panel SHA256
  `2d596013dccecc2978f648ce8ec9552e3a1ed8154d4326eb8b32c1ddb236e881`. Nowcast for the weeks ending
  24 October to 21 November.
- **Why the nowcast changed:** nowcasts of the five newest onset weeks were rerun from the 24
  October, 1, 8 and 15 November releases (each with only the data and delay file of that release)
  and scored on the 22 November counts, 20 weeks, mean WIS over 23 sample quantiles, natural scale
  (lower is better). Release-pair model alone (as submitted on 21 November): national 25.3, health
  zones 0.836, 90% intervals covering 70% of weeks, median 13 cases too high on average. Daily-delay
  model with cases spread evenly over the week: 24.3, 0.844, 70%, 28 too low; without the entry lag
  41.4; with its lag fitted on the latest release pair only 32.2; with a delay per province 25.3 and
  0.901; with the trend (as now) 24.4, 0.857, 55%. Half trend daily-delay and half release-pair
  draws: **19.9, 0.800, 80%**, 19 too low; half even-spread and half release-pair: 20.7, 0.813. The
  two models err in opposite directions (the daily one misses backlog releases such as 17 → 24
  October). Dividing each onset day by its own completeness, the direct use of daily counts, was
  worse (newest days carry a handful of cases and near-zero completeness). Four origins only, and
  the mix was picked after seeing them. Script `scripts/ebola_daily_nowcast.py`; results and figure
  in `data/ebola/daily-nowcast-backtest/`.
- **Comparison run:** the same 12 fits sampled from the release-pair nowcast alone
  (`data/ebola/ensemble-2026-11-28-pairs`, jobs 10519862–64): national nowcast 450 and 478 for the
  weeks ending 7 and 14 November, forecast 421 to 392; within 5% of the submitted file.
- **File:** `data/ebola/ensemble-2026-11-28/hub/model-output/ACCIDDA-Chromantis/2026-11-28-ACCIDDA-Chromantis.csv`,
  SHA256 `2401a7e739c60cdba79a28eb06951bd5071c39407563f1c9e6354a039fd42868`, 68,400 sample rows
  (100 × 76 locations × 9 weeks); country = sum of provinces = sum of health zones in every
  trajectory. Merged on Longleaf (the laptop's nowcast differed by one case). Every-location
  figures, with the release-pair comparison: `projection-all-locations-2026-11-23.pdf` and
  `compare-nowcast-2026-11-24.pdf` in that folder.
- **This forecast (country):** reported 528, 468, 418, 361 and 127 for the weeks ending 24 October
  to 21 November; nowcast medians 530, 481, 456, 471 and 457 (5–95% for 21 November 369–697).
  Forecast medians for 28 November to 19 December 439, 433, 424 and 413; 5–95% for 28 November
  284–660. On the submission day OHTJHU-BM was close (nowcast 426, 456, 471; forecast 452–468),
  the baseline flat at 418 and pedro-zonemix higher (551–644). Our forecast drifts down about 2%
  a week; the drift comes from the trained models, not the nowcast.
- **Last round's check:** see the 21 November entry, scored on the 22 November release.

### Reference date 21 November 2026

[PR 134](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/134) was opened on 17 November 2026 at
20:55 UTC from branch `ACCIDDA-Chromantis-2026-11-21` of `jcblemai/BDBV-Modeling-Hub` (commit `7f6c1ef`),
based on the Hub's `main` at `8586760`, with `forecast_date` 2026-11-17. Hub validation passed;
merged on 17 November 2026 at 21:21 UTC (commit `f340b1d`).

- **Model:** the same three recipes × four seeds (42–45), retrained with nowcast noise 0.5 (as in
  the 14 November resubmission) on West Africa 2014–15, Kivu 2018–20 and BDBV weeks through
  10 October 2026, latest values, labels 1–4 weeks ahead. Fitted on the jlessler GPUs from
  `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261121`.
- **Nowcast change:** the release-pair growth per lag became the geometric mean of the two latest
  release pairs instead of every pair since 9 October. The 8 and 15 November pairs agreed on much
  slower late growth (share added at lag 2: 0.018 and 0.025, against 0.09–0.20 before), and the
  all-pair average had overshot the national count of weeks 1–2 weeks old by 10–22% in the 7 and
  14 November rounds. Rerun on the 24 October, 1 and 8 November releases against the 15 November
  counts, the two latest pairs gave mean national WIS 35.1 against 36.1. The all-pair version was
  run alongside (`data/ebola/ensemble-2026-11-21-allpairs`: nowcast 399 and 382 for the weeks
  ending 7 and 14 November, forecast 389 to 347).
- **Operational inputs:** Hub release of 15 November (Hub commit `8586760`), panel with BDBV weeks
  ending 14 February to 14 November (66 health zones, 8 provinces), `BDBV_INCOMPLETE_FROM`
  31 October, panel SHA256 `a0487879e2f973fcde87b1d734306b1b094732f58a6e8d6b9ae15f24edfd99ba`.
  Nowcast for the weeks ending 17 October to 14 November.
- **File:** `data/ebola/ensemble-2026-11-21/hub/model-output/ACCIDDA-Chromantis/2026-11-21-ACCIDDA-Chromantis.csv`,
  SHA256 `4d68b6ccda01d612b1f594acc73a8200d87c0192e36b8471c0b4dbd0a2124d82`, 67,500 sample rows
  (100 × 75 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
- **This forecast (country):** reported 427, 496, 411, 279 and 90 for the weeks ending 17 October
  to 14 November; nowcast medians 431, 508, 428, 347 and 328. Forecast medians for 21 November to
  12 December 328, 306, 290 and 282; 5–95% for 21 November 238–486. On the submission day
  OHTJHU-BM was nearly identical (346, 330, 344, then 331 to 300); ACCIDDA-insightcast, MOBS-GLEAM,
  NTUCPH-LLM and both UQPSU models were flat at 430–490, pedro-zonemix 376–429, the baseline 411.
- **Last round's check:** the 14 November file scored against the 15 November release on its
  nowcast weeks ending 10 October to 7 November (mean WIS, 23 sample quantiles, natural scale):
  national 33.2 against 12.4 for OHTJHU-BM, 40.2 for ACCIDDA-insightcast and 54–88 for UQPSU-SEIHRD_CTMC,
  pedro-zonemix and both seabbs models; health zones 0.53 against 0.75 for ACCIDDA-insightcast and
  0.95–1.11 for the seabbs models (330 zone-weeks). The two 14 November files share the nowcast
  and score the same on these weeks.
- **Checked on 22 November:** this file was too low. The 15 November release added 287 cases
  (461–696 in earlier release pairs) and the 22 November one 650: the slowdown was reporting, not
  fewer cases. The weeks ending 7 and 14 November now stand at 418 and 361 (nowcast 347 and 328;
  the 14 November week is still growing). On the weeks ending 17 October to 14 November, national
  WIS 20.0, sixth of nine (seabbs-renewal 13.5, seabbs-rwnowcast 14.8, NAU-EpiPathsty 16.0,
  ACCIDDA-insightcast 17.6, pedro-zonemix 19.0, OHTJHU-BM 22.0, UQPSU 34.9 and 43.2); health zones
  0.73, best of the teams with zones (ACCIDDA-insightcast 0.82, seabbs 0.88 and 0.91, NAU 0.89).
  Reacting to the latest release pair made this round worse; the 28 November nowcast keeps half
  its draws from a model that does not.

### Reference date 14 November 2026, resubmission

[PR 122](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/122) was opened on 11 November 2026 at
02:30 UTC from branch `ACCIDDA-Chromantis-2026-11-14-resub` (commit `5554927`), with `forecast_date`
2026-11-11. Hub validation failed only because the submission window had closed (the bot reported
the content valid); the Hub merged it on 11 November at 14:09 UTC (commit `242ebc6`). The Hub file
holds both forecasts, `forecast_date` 2026-11-10 (PR 117) and 2026-11-11: 135,000 rows, SHA256
`b0da37b14ea72e51fb4947f17e1599e6612e28d88aa6895b5f57fb4fbed039a6`
(`data/ebola/resubmit-2026-11-14/`).

- **Change:** the 12 fits were retrained with artificial nowcast noise (`scripts/ebola_noise.py`,
  strength 0.5) on the training inputs only: the last five history weeks of each training episode
  get a log-scale factor shared by all locations (standard deviation 0.35, 0.2, 0.12, 0.06 and 0.03
  times the strength for weeks 0–4 old, set from the 31 October and 7 November nowcast errors) and
  a smaller independent term per location; labels are unchanged. Trained on final counts only, the
  models had trusted the newest week fully: across one file's trajectories, a newest week 10% higher
  gave a national forecast about 17% higher four weeks ahead. Same nowcast, release (8 November),
  training data (through 3 October) and recipes. Folders `data/ebola/ensemble-2026-11-14-noise05`
  (submitted) and `-noise1` (strength 1), comparison `data/ebola/compare-2026-11-14-noise.pdf`.
- **This forecast (country):** nowcast unchanged (392 for the week ending 7 November). Forecast
  medians for 14 November to 5 December 427, 398, 382 and 372 (the first file: 372, 336, 318 and
  308); 5–95% for 14 November 256–717.
- **Checked on 22 November:** national WIS 17.3 on the weeks ending 10 October to 14 November,
  third of eight files on those weeks, after the first 14 November file (15.9) and OHTJHU-BM (16.4).

### Reference date 14 November 2026

[PR 117](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/117) was opened on 10 November 2026 at
18:11 UTC from branch `ACCIDDA-Chromantis-2026-11-14` of `jcblemai/BDBV-Modeling-Hub`, based on the
Hub's `main` at `f8dcc3b`, with `forecast_date` 2026-11-10. Hub validation passed; merged on
10 November 2026 at 18:34 UTC (commit `c9fe11e`).

- **Model:** no code change to the nowcast or the recipes. The same three recipes × four seeds
  (42–45), retrained on West Africa 2014–15, Kivu 2018–20 and BDBV weeks through 3 October 2026
  (five-week rule), latest values, labels 1–4 weeks ahead. Fitted on the jlessler GPUs from
  `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261114`.
- **Operational inputs:** Hub release of 8 November (Hub commit `f8dcc3b`), panel rebuilt with BDBV
  weeks ending 14 February to 7 November (9,979 cases; still 66 health zones and 8 provinces).
  `BDBV_INCOMPLETE_FROM` moved to 24 October. Nowcast for the weeks ending 10 October to 7 November.
  Its growth per lag now averages four release pairs, including the slow 1 → 8 November pair (see the
  7 November check below), so it is lower than last week's: lag 1 0.30 (was 0.34), lag 2 0.08 (was
  0.12), and the lag-2 spread is 1.0 on the log scale (was 0.42).
- **Hub change:** the Hub moved health zone CD-HK-19 (Manika) from Haut Katanga to Lualaba while
  keeping its code. Our code takes the parent from the location code, which would put it under CD-HK.
  It has no cases and is not in our file, so nothing changed this round; this must be handled if it
  ever reports a case.
- **File:** `data/ebola/ensemble-2026-11-14/hub/model-output/ACCIDDA-Chromantis/2026-11-14-ACCIDDA-Chromantis.csv`,
  SHA256 `7abdbd7a3684e76828965c7be85e495806e07f96f48bb69c00baec3ce7c93bd5`, 67,500 sample rows
  (100 × 75 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
- **This forecast (country):** reported 473, 420, 482, 349 and 68 for the weeks ending 10 October to
  7 November; nowcast medians 478, 442, 534, 500 and 392 (5–95% for 7 November 266–622). Forecast
  medians for 14 November to 5 December 372, 336, 318 and 308; 5–95% for 14 November 200–713. On the
  submission day, between OHTJHU-BM (nowcast 340 for 7 November, forecast about 330) and
  ACCIDDA-insightcast (404, about 415); MOBS-GLEAM, NTUCPH-LLM, pedro-zonemix and the baseline were
  higher (420–500).
- **Last round's check:** the 7 November file scored against the 8 November release on the weeks
  ending 3–24 October (mean WIS over 23 sample quantiles, natural scale, lower is better; the week
  ending 24 October will still grow a few percent). Health zones about level with the other teams:
  0.65 vs 0.71 for ACCIDDA-insightcast and 0.60 for both seabbs models on 66 zones, 0.79 vs 0.77 for
  OHTJHU-BM and pedro-zonemix on 54; 90% intervals covered 90% of zone-weeks. Country and provinces
  too high: national WIS 41 vs 41 for ACCIDDA-insightcast, 4 for OHTJHU-BM, 14 for UQPSU-national_level,
  21–23 for the seabbs models and 33 for pedro-zonemix (all on the same four weeks),
  with the weeks ending 17 and 24 October outside the 90% interval (nowcast 492 and 618; now 420 and
  482). The 31 October file, scored the same way on the weeks ending 26 September to 24 October, was
  close: national medians 430, 509, 489, 426 and 429 against 433, 503, 473, 420 and 482, all inside
  the 90% interval.
- **Why the 7 November nowcast was high:** the 1 → 8 November release added far fewer cases to
  recent weeks than any earlier release pair (461 cases in 7 days against 507–696; share added at
  lag 1 0.18 against 0.29–0.40, at lag 2 0.02 against 0.10–0.20). The 7 November nowcast had averaged
  the earlier, faster pairs, one of them spanning 8 days (24 October → 1 November) and one looking like
  a backlog (17 → 24 October, large additions even at lags 3–4). Rerunning it from the 1 November
  release with all cases (imputed onsets included, as before 3 November) gave the same 614 for the
  week ending 24 October, so the 7 November nowcast changes were not the cause. Using only the latest
  pair's growth gave 584; dropping the pull toward the previous three weeks' level gave 638. The
  spread at lag 1 (0.2, the floor) was too narrow. Whether the slowdown is fewer infections or slower
  reporting cannot be told yet.

### Reference date 7 November 2026

[PR 96](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/96) was opened on 3 November 2026 at
14:58 EST from branch `ACCIDDA-Chromantis-2026-11-07` of `jcblemai/BDBV-Modeling-Hub`, based on the
Hub's `main` at `b66c182`. From this round every row carries `forecast_date` (here 2026-11-03), checked
against the date of the PR in Africa/Kinshasa. Hub validation passed; merged on 4 November 2026 at
09:07 UTC (commit `fb5c2de6`). Checked against the 8 November release in the 14 November entry.

- **Model:** the same three recipes × four seeds (42–45), retrained on West Africa 2014–15, Kivu
  2018–20 and BDBV weeks through 26 September 2026 (one week later than the 31 October file, keeping
  the five-week rule), latest values, labels 1–4 weeks ahead. Fitted on the jlessler GPUs (L40 and H100)
  from `/hickory/proj/jlessler/projects/tapestry-all/ebola-20261107`.
- **Nowcast changes:** a spread per lag instead of one pooled spread (the 31 October file put the
  newest week's 95th percentile at 1,130 national cases from 91 reported), and the model now runs on
  cases with an observed onset date only. Cases the Hub gave an imputed onset are added unchanged, and
  the cases still to come get 14% on top for those without onset date. The report week ending
  31 October carried 141 cases without onset date (40–90 before), 59 of the newest week's 150 cases.
  Scaling them as early reports had put the newest week at 652; with the change it is 626.
- **Operational inputs:** Hub release of 1 November (Hub commit `b66c182`), panel rebuilt with BDBV
  weeks ending 14 February to 31 October (9,477 cases). Nowcast for the weeks ending 3 to 31 October,
  fitted on the 24 October → 1 November release pair.
- **File:** `data/ebola/ensemble-2026-11-07/hub/model-output/ACCIDDA-Chromantis/2026-11-07-ACCIDDA-Chromantis.csv`,
  SHA256 `daf23a9246200827b6e724defa47514384c46de7ad8eab1f40531c7a2c0a887e`, 67,500 sample rows
  (100 × 75 locations × 9 weeks); country = sum of provinces = sum of health zones in every trajectory.
- **This forecast (country):** reported 492, 465, 409, 381 and 150 for the weeks ending 3 to 31
  October; nowcast medians 496, 490, 492, 618 and 626. Forecast medians for 7 to 28 November 647, 686,
  697 and 700; 5–95% for 7 November 442–959. Higher than OHTJHU-BM, UQPSU-oldSchool and both seabbs
  models this round, close to NTUCPH-LLM and pedro-zonemix. Run from the 24 October release, the same
  nowcast was 4–10% above the now nearly final values of the weeks ending 3–17 October.
- **Last round's check:** the 31 October file scored against the 1 November release on weeks at least
  two weeks old (mean WIS over 23 sample quantiles, lower is better): health zones 0.80 vs 1.04 for
  ACCIDDA-insightcast on their 45 shared locations, 0.58 vs 0.77 for OHTJHU-BM on 62.
- **Record:** plots and summary in `data/ebola/ensemble-2026-11-07/`.

### Reference date 31 October 2026

**First BDBV Modeling Hub submission.** [PR 71](https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/71)
was opened on 27 October 2026 at 18:49 EDT from branch `ACCIDDA-Chromantis-2026-10-31` of the
fork `jcblemai/BDBV-Modeling-Hub`, based on the Hub's `main` at `07b9844d`. It adds the model
metadata (commit `db483a2`) and the forecast (commit `84c4705`). Merged at 19:43 EDT the same
evening. The local Hub clone was `../hubs/BDBV-Modeling-Hub` (moved to `production/hubs/BDBV-Modeling-Hub` on 24 November).

- **Model:** as described above, 12 fits, trained through 19 September 2026.
- **Operational inputs:** Hub target data release of 24 October (Hub commit `07b9844d`),
  built into `data/ebola/panel.npz` (168 locations over the three outbreaks; BDBV weeks
  ending 14 February to 24 October 2026, 8,955 cases). The nowcast covers the weeks ending
  26 September to 24 October.
- **File:** `data/ebola/ensemble-2026-10-31/hub/model-output/ACCIDDA-Chromantis/2026-10-31-ACCIDDA-Chromantis.csv`,
  SHA256 `6ddf74aae31244a7a750b079c4581a1132fe65a2a867ca2a626c3a14cc7c33a2`, identical to the
  merged Hub file at merge. On 30 October the Hub added a `forecast_date` column to every 31 October
  file (Hub commit `e86288c`), so the file now on the Hub's `main` differs from ours by that column. 67,500 sample rows: 100 trajectories × 75 locations × 9 weeks. In every
  trajectory the country equals the sum of provinces and of health zones.
- **This forecast (country):** reported cases in the 24 October release for the weeks ending
  26 September to 24 October were 420, 478, 413, 262 and 91; the nowcast medians are 430,
  509, 489, 426 and 429. Forecast medians for the weeks ending 31 October to 21 November are
  392, 374, 363 and 357; the 5–95% range for 31 October is 179–1,030.
- **Record:** settings, summary and plots (`projection.png`, `projection-all-locations.pdf`)
  are in `data/ebola/ensemble-2026-10-31/`. They have not been copied to
  `production/submissions/2026-10-31/`.

# Chromantis respiratory forecasting research through Saturday

Take over the ongoing search for better flu, RSV and COVID-19 forecasts. Work autonomously through **Saturday, December 19, 2026 at noon Eastern**. Use the remaining time to test promising ideas thoroughly, follow the evidence and leave a ranked recommendation for each disease and target. Keep this research separate from production. Do not change releases, submissions or pull requests.

Start in `/Users/chadi/Research/chromantis`. Read `AGENTS.md`, the [respiratory campaign](codex://threads/01a2672b-3427-79c3-a1d3-94f02ec9ca90) and [Analyze top FluSight models](codex://threads/01a267d1-be1b-7e91-a2f6-b771a98985f4). Check the current queue and results before launching anything. A 30-minute heartbeat was active in the original thread at handoff. Keep a single campaign manager. If taking over scheduling, pause the previous heartbeat before enabling its replacement. Preserve running Slurm jobs. If the cutoff has passed, report the results and stop.

## Research question

Can we better predict whether a rise will continue, slow or reverse two and three weeks ahead, while preserving current-week accuracy and well-calibrated intervals? Seek one common process for choosing models. Prefer similar architectures when performance is effectively tied. Fit separate disease weights and allow different choices for admissions and emergency department (ED) visit shares when evidence supports them.

## Where we are

Start with `production/output/live-20261216/scores/submission-and-fit.html` and `output/resp-20261216/admissions-by-horizon.csv`. In that CSV, the two numbers in a blend name give the challenger weights at horizons 0–1 and 2–3 respectively. The December 16 comparison used archived Wednesday inputs from October 14 through December 9, 2026 for flu and RSV, and November 4 through December 9 for the six matching COVID-19 filings. Outcomes were available through December 12. The latest issues have fewer observed horizons. Each available state or DC, date and horizon has equal weight. Lower weighted interval score (WIS) is better.

The fixed models were fitted on 2022–23 through 2025–26 using simulated preliminary reports and revised future admissions and ED shares as labels. The new models also reconstructed the four most recent revised weeks. We replayed those fitted models on the archived inputs. The actual filings include changes of model and manual edits. These 2026–27 weeks influenced model selection, so treat them as retrospective evidence.

| State/DC admissions WIS | Filed | Earlier fixed model | Challenger | Equal quantile blend |
|---|---:|---:|---:|---:|
| Flu | 42.02 | 40.61 | 39.40 | 37.49 |
| RSV | 5.422 | 5.381 | 5.529 | 5.274 |
| COVID-19 | 17.89 | 17.59 | 19.88 | 18.18 |

- **Flu.** The parent is B7, three neural models including two with Kinsa and one pretrained on historical ILI. Pair it with the exact-date holiday model. The December calendar-free ensemble scored 67.77. Keep it as a separate comparator. On the same 1,530 tasks, the B7–holiday blend beats NAU-ABERT on current-week log WIS (0.143 vs 0.156) and trails at week three (0.199 vs 0.182). ABERT's precise training seasons are unknown. The holiday model alone gets 0.184 at week three. Using it alone at horizons 2–3 while retaining 50/50 at 0–1 reduces this fall's raw WIS to 36.95, but raises raw WIS in both earlier held-out falls. Investigate that reversal.
- **RSV.** The parent has four models. The challenger is a recurrent network using RSV history, nearby states and a season summary. The blend improves admissions overall but loses 6.7% to the filings over the last three issues. The challenger improves ED WIS by 10.8%. Separate the start of mandatory admissions reporting on November 2, 2024 from established reporting in 2025–26. A fold can have only one usable training season for admissions.
- **COVID-19.** The parent has six models. The challenger is a recurrent network with COVID-19 history and national trends. The blend improves ED WIS by 10.8% versus filings while worsening raw admission WIS by 1.6%. Find out whether the admission loss is concentrated in large states, a particular horizon, overly narrow intervals or an incorrect median trajectory. Include summer waves.

## Already running

From the Longleaf checkout at `/hickory/proj/jlessler/projects/tapestry-all/tapestry`, inspect the queue with the commands below. The initial training arrays are 13472348 and 13472374. The archive arrays are 13472351 and 13472377. Ranking jobs are chained. Verify completion from manifests and logs. Planned rows are not completed runs. Keep the older paused December 11 jobs separate.

```bash
M=experiments/resp-20261216/manage.sh
bash "$M" status
squeue -a -u "$USER" -o "%i %j %T %M %R"
# Use once the respective forecasts are available
bash "$M" rank-reported rp16-flu
bash "$M" rank-archived rp16-flu
bash "$M" rank rp16-joint
# Original planning and launch commands for reproduction only
# bash "$M" plan
# bash "$M" launch
```

The 128 flu runs compare the exact holiday model to training with seasonal dates shifted by up to five weeks while holidays stay on their actual dates. The 256 three-disease runs fit separate recurrent networks by pathogen. Compare national context with neighboring states plus season summary, and direct quantiles with gradual growth trajectories. The two spatial designs also differ in season summary, so isolate the two changes before attributing any gain to geography.

Each design has two learning rates, eight paired seeds and four training conditions. Compare the original objective, randomized season weights, 70% of the four-week forecast weight on horizons 2–3, and both changes together. The season experiment mixes 25% of the original weighting with 75% from one normalized exponential draw per training season and seed. It preserves each target and location's total weight, including sparse RSV admissions. It changes the influence of existing epidemics without adding new ones. Validation stays unchanged. Evaluate the combined predictive distributions as well as individual fits.

## What to explore next

1. **Understand the errors before expanding the search.** Use the stored forecasts to decompose errors by horizon, reporting age, state size, epidemic phase and target. Compare median error, coverage and interval width. Inspect raw and log WIS together. Test whether the models make complementary errors on the same issues. Use external teams' filings for comparison only. A median substitution is a diagnostic and cannot identify why a model succeeds.

2. **Test a small set of practical improvements first.** Compare fixed 50/50 with a small grid of weights shared across horizons 0–1 and 2–3. Test separate weights for admissions and ED. Fit interval adjustments around a fixed median by target and horizon using only out-of-fold residuals available before evaluation. Evaluate an untouched season, then swap seasons as a retrospective sensitivity check. Keep a simple fixed blend if the ranking is unstable. Compare calibrated and uncalibrated forecasts on identical tasks.

3. **Condition on the observed part of the epidemic.** Inspired by puca and EMBERS, retrieve plausible historical continuations using the observed prefix only. Match level, slope, acceleration, timing and regional dispersion after scaling on training data. Compare a local continuation, a weighted distribution over historical paths and a model that learns how much to rely on each. Exclude the entire held-out season across all locations from the library. Compare a simple retrieval baseline with a trajectory feature inside the existing neural forecaster. Test whether the mechanism helps around turns and peaks beyond the best growth decoder. For 12-week trajectories, retain the earlier comparison of joint four- and twelve-week peak losses.

4. **Increase the diversity of epidemics seen in training.** Previous pretraining on raw ILI, ILI times positivity, separate A/B waves and positivity alone gave mixed results. The stronger next question is whether a shared encoder can learn from each source predicting its own future, then transfer to real admissions and ED labels. Keep source identity, scaling and missingness explicit. Start with the existing pre-August 2022 panel. Include actual FluSurv-NET rates if coverage supports a matched test. Separately test pretraining on simulated early, late, double and asynchronous waves followed by identical modern fine-tuning. Compare to modern-only training with equally serious optimization and an extra-training-steps control. Never count ILI-derived curves as historical hospital admissions.

5. **Test signals that could distinguish otherwise similar trajectories.** Audit what was actually available on each Wednesday before using flu A/B composition, positivity changes or connectivity-weighted growth. Measure the incremental gain over the same model with own history, national context and ordinary neighbors. Include a missingness-only comparison. If an archive cannot reproduce publication dates, keep that signal out of the operational comparison. Deprioritize another broad sweep of general covariates without a concrete error it might fix.

6. **Allow limited within-season learning.** Compare frozen fits, a small update to the output layer and a conservative update to ensemble weights. At each issue use only labels released by that deadline and enforce the reporting lag separately for each horizon. Replay the entire sequence forward. Compare to a frozen model seeing the same updated inputs. If labels cannot be reconstructed as of each date, report the limitation and skip that treatment.

Use judgment about the order after the first results. Give promising alternatives a fair choice of learning rates, stopping rules, capacity and seeds. If gains stall, design a new experiment around a specific observed failure. Do not spend the remaining time repeating nearly identical configurations.

## Evidence and decision rules

- Hold out 2024–25 and 2025–26 in turn. Train on the other three seasons of 2022–23 through 2025–26. Call this leave-one-season-out validation. It can use later seasons for an earlier test. Add a chronological check where possible. Keep fitting-season WIS separate from both.
- Compare archived Wednesday inputs with gaps left unavailable and the historical panel that fills missing reports with revised values. Use the same saved networks for these two evaluations. Separate fresh, stale and absent reports. Changes to training histories or prediction labels require new fits.
- Score state/DC admissions in raw and log units, ED shares in percentage points and US forecasts separately. Report horizons 0–3, rise, peak, decline, 50% and 90% coverage, bias, number of matched tasks and sensitivity to removing each issue. Use realized peaks only for retrospective scoring. Keep all states together when resampling issue weeks. Report season-specific results and seed variability.
- Confirm the strongest ideas with fresh paired seeds. Compare against the best existing fixed model, the actual filings and the 50/50 blend. For finalists, refit on all four completed seasons and replay the archived 2026–27 inputs. Freeze the shortlist before looking at genuinely new outcomes. Distinguish promising retrospective results from prospective evidence.
- Prefer the simpler shared architecture when the differences are smaller than the observed variability. Explain disagreements between raw and log scores, admissions and ED, or average and peak performance. It is acceptable to recommend keeping the existing model.

## Execution and handoff

Keep available lab GPUs busy with useful work. Chain follow-on runs in Slurm before current jobs finish. Use regular Longleaf GPUs where helpful. Budget time for replays, scoring and retries. Keep all work synchronized with GitHub and Longleaf. Commit with one-line messages under Joseph Lemaitre as sole author. Include the plan, launch, status and rank commands for every new batch. Keep raw results in the experiment caches.

Give concise updates for material findings or blockers. By Saturday noon Eastern, deliver a decision table by disease and target, a few representative forecast plots, what improved, what failed, which results depend on missing data or a single season, and the most valuable next experiment. State which runs actually finished. Pause the campaign heartbeat at the cutoff.

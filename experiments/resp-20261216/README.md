# What to keep for the next respiratory model

**December 18, 2026.** Keep four-week sampled paths. Train the flu model to predict weekly changes and learn how Christmas affects the level relative to the last report. For RSV and COVID, keep the existing neural ensembles as admission benchmarks and test a fixed 50% tree contribution for emergency department (ED) shares. Leave production unchanged.

## What improved

Each cell gives state and DC weighted interval score (WIS) before → after, across forecast weeks 0–3. Lower is better. Admissions use counts and ED shares use percentage points. The comparisons use the same issues and outcomes within each row.

| Target and change | 2024–25 | 2025–26 | Decision |
| --- | ---: | ---: | --- |
| Flu admissions, add relative holiday effects to the path model | 45.43 → 41.87 | 29.13 → 27.55 | Keep the effect. Check week 0 separately. |
| Flu ED, same change | 0.3844 → 0.3603 | 0.2904 → 0.2677 | Keep the effect. |
| RSV admissions, average the four-model ensemble with trees | 16.02 → 15.69 | 8.51 → 8.44 | Keep the four-model reference. The gain is small and week 0 worsened in the second season. |
| RSV ED, same average | 0.0503 → 0.0444 | 0.0392 → 0.0349 | Keep the average as the benchmark. |
| COVID admissions, average the six-model ensemble with trees | 26.09 → 27.28 | 14.47 → 16.21 | Keep the six-model ensemble alone. |
| COVID ED, same average | 0.1303 → 0.1236 | 0.1103 → 0.0976 | Keep the average as the benchmark. |

**Evaluation.** Hold out each column's season across all locations and train on the other three seasons from 2022–23 through 2025–26. This uses a later season to evaluate 2024–25. All fits learned revised future admissions and ED shares. RSV admission labels start November 2, 2024, leaving one usable training winter per fold. Admission task counts were 10,030 and 10,302 for flu and COVID, 7,956 and 10,302 for RSV. ED counts were 10,098 and 10,302 per disease. US forecasts are excluded.

Use the [documented publication schedule](../../docs/data/index.md#assumed-publication-schedule). All six targets are available through the latest completed Saturday (T−0). The reported replay uses the archived value when present and a later reference value to fill a missing report when available. This matters especially for 2024–25 ED. The table never switches models based on gaps before filling. An unfilled archive replay answers a separate question about interruptions.

**Selection.** Fall 2026 did influence earlier design decisions. Both completed seasons were also inspected repeatedly. The table excludes 2026–27, and none of these gains is an independent estimate of future performance.

## How to build on the evidence

**Flu.** Use the sampled multilayer perceptron with neighboring states, actual holiday dates and weekly variation. It trains on simulated preliminary histories to reconstruct four revised recent weeks and forecast four revised future weeks. Two changes are worth carrying forward.

1. Add a loss on signed changes between future weeks with weight 2. In a repeat with eight fresh seeds, we averaged scores over both learning rates and both noise settings. Admission WIS improved from 50.50 to 49.17 and 28.18 to 27.26. ED improved from 0.3862 to 0.3744 and 0.2948 to 0.2770. These are the same two held-out seasons, in table order.
2. Learn separate effects for Christmas week and the following week for each target. Subtract the effect already in the last visible report so a holiday spike need not persist. The table compares retraining with and without these offsets at gain 4, holding the change loss fixed. Both versions hid the newest ED week in half the training examples. Scores average the eight-seed mixtures at two learning rates, with and without additional nationwide training gaps. All eight paired comparisons per target improved across the two seasons. These comparisons share the same two winters.

The holiday change improved weeks 2–3 admission WIS from 59.67 to 54.75 and 36.26 to 33.95. Week 0 moved from 23.71 to 22.48 and 17.65 to 17.80. **Keep the existing flu blend in the comparison.** The fixed 50/50 average of B7 and the original exact-date holiday network scored 48.55 and 27.12 on admissions, 0.3573 and 0.2946 on ED. B7 mixes three neural recipes, two with Kinsa and one pretrained on historical ILI. The original holiday network also reconstructs recent weeks. Both used the same training folds, simulated preliminary histories and revised future labels. The new model has yet to beat that blend consistently.

**RSV and COVID.** Use held-out fits of the [four RSV recipes](../../production/releases/rsv-four-cs050.json) and [six COVID recipes](../../production/releases/covid-blend-20261202.json). They mix neural models using simulated preliminary histories, including broader respiratory inputs for RSV and national context for COVID. The table adds separately fitted seven-leaf boosted quantile trees by averaging corresponding weekly quantiles 50/50. The neural fits stay fixed. The trees use simulated preliminary histories of each disease, nearby and national trends and calendar dates. They learn changes to revised future levels on a fourth-root scale. At evaluation they receive corrected T−0 histories. No extra outage masking or wave rescaling enters this tree comparison.

For COVID ED, weeks 2–3 improved by 6.2% and 13.3%. Check calibration before adopting the blend. Its nominal 90% ED intervals covered 88.0% and 84.8% for COVID and 85.2% and 89.8% for RSV.

## One next test

Freeze the choices above before new outcomes arrive. Compare each native path model with the same draws adjusted to match the proposed weekly quantiles, preserving draw identity across states, targets and weeks. Weekly quantile averages alone do not establish trajectory quality. Score peak week, peak size and reversal after a rise alongside week 0 and weeks 2–3 WIS, log admission WIS and interval coverage. Define rises from the same T−0 inputs the model saw. Use a forward replay for development and reserve future issues for confirmation. Drop the outage-driven model switches and avoid further tuning on fall 2026.

## Where the evidence lives

- The [flu change-loss repeat](rp16-flu-confirm.json), [holiday comparison](rp16-flu-pulse.json) and [tree implementation](trees.py) retain the useful settings. The [original analysis code](https://github.com/ACCIDDA/chromantis/tree/14b673473bac1cdfd9e62a02a0737c3f0b30ba94/experiments/resp-20261216) records the full search.
- Under `output/resp-20261216/`, use `rp16-flu-confirm-paired.csv` and `rp16-flu-pulse-paired.csv` with `kind=mixture`, `resp-trees-confirm-weekly.csv` with `parent` and `change-7+parent`, and `decision-overall.csv` with `equal_blend`. Filter to `inputs=reported`, `group=states` and the two completed seasons. The flu contrasts are `change0` versus `change2` and `baseline` versus `relative`.
- [Trajectory export](export_paths.py) preserves 128 complete draws per issue in `data/experiments/rp16-direct/archived-trajectories.parquet`. Group by disease, reference date and draw ID. These examples use unfilled archives and earlier models. They illustrate the output format only.

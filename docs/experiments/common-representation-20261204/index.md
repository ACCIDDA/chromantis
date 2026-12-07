# Common flu representation, growth and source experts (Codex thread, 4–7 December 2026)

A Codex session tested several ideas for a "common representation" of flu activity and for a better
inductive bias near turning points. This page records what was run and what it shows, and how far it
can be trusted. The code is in `experiments/shared-wave-20261203`, `masked-signals-20261204`,
`production-masked-signals-20261205`, `production-future-signals-20261205`, `flu-growth-20261206` and
`flu-source-experts-20261206`. The summary tables Codex produced are in
`output/codex-common-representation-20261204/` (on Longleaf under `tapestry-all/tapestry/output/`);
the fits are in the run caches of the Longleaf checkout `tapestry-all/tapestry/data/experiments/`.

Scores are WIS of log(1 + weekly flu admissions) averaged over the 50 states and DC ("state log WIS");
lower is better. "B7" is the three-recipe mixture submitted in October, "Bes" the single recipe
submitted from 17 October. Neither is the baseline of record: the flu search of 20–23 November
(`experiments/flu-search-20261120`) recommended masked candidate A, and none of these tests compared
against it.

## What was tested

**1. One shared ED/admissions curve** (`shared_wave`, a new decoder). One sampled activity curve drives
both flu ED share and admissions, with admissions following it with a learned 0–2-week lag. It was
trained on 2022–23 to 2024–25 with Codex's own experimental recipe (not B7 or Bes), and evaluated on
2025–26 archived reports with no finalized fill. The first round (8 seeds) was 3.5% better than the same
recipe with the ordinary sampled decoder. On 6 fresh seeds it was 0.8% better overall but 17.8% worse in
the weeks within two weeks of each state's peak, and worse on counts, nationally and on ED share. All
six refinements (peak loss, smaller network, shallower decoder, …) kept the peak penalty. The 2025–26
season was used both to choose refinements and to score them.

**2. Masked-signal prediction** (`masked_signal_weight`): an extra training loss in which one whole
input signal is hidden and the network's shared context must reconstruct its past. With Codex's
experimental recipe (trained 2022–25, evaluated on 2025–26 archives, 24 seeds) weight 0.05 was 1.4%
better than the same recipe without the loss. That experimental recipe itself was 46% worse than our
actual October–November 2026 submissions, so the comparison only says that the loss helped a weak
model. With the exact October B7 and Bes recipes (trained on frozen September data, 2022–23 to
2025–26, 32 seeds each; evaluated on the eight 10 October–28 November 2026 reference dates against
outcomes known on 2 December), the loss made both slightly worse: B7 +0.5%, Bes +0.7%, within seed noise.

**3. Future-signal prediction from input subsets** (`future_signal_weight`, `future_signal_inputs`):
the same B7 and Bes recipes on the same data and dates. An extra head predicts the next four weeks of
admissions, ED share, ILINet and lab positivity, sometimes from a subset of the inputs; ILINet and lab
positivity were also added as network inputs, with mature training histories.

| State log WIS, 10 Oct–28 Nov 2026 (8 dates, preliminary outcomes) | B7 | Bes |
|---|---:|---:|
| October recipe | 0.1882 | **0.1742** |
| + ILINet and lab positivity as inputs | 0.1804 | 0.1818 |
| + future-signal head, all inputs, weight 0.05 | **0.1784** | 0.1807 |
| + future-signal head, input subsets, weight 0.05 | 0.1809 | 0.1813 |
| + future-signal head, all inputs, weight 0.20 | 0.1788 | 0.1758 |
| + future-signal head, input subsets, weight 0.20 | 0.1806 | 0.1772 |

The covariates helped B7 and hurt Bes. The flu search had already tested ILINet and lab positivity on
the masked members over two completed seasons and found them level (round 22). The head trained on
input subsets predicted future lab positivity and ILINet better when those histories were withheld,
which is expected for a model trained that way. It did not help the admissions forecast. At horizon 0
its ILINet prediction was worse than carrying the last value forward.

**4. A ridge growth model blended 50/50** with B7 or Bes, and a hospital-coverage-aware nowcast
correction. B7 and Bes were refit on 2022–23 to 2024–25 and evaluated on 2025–26 archives; the October
fits were evaluated on 10 October–28 November 2026. The blend was worse in both periods: Bes 0.3568 →
0.3639 in 2025–26, and 0.1742 → 0.1898 in 2026–27. It helped in falling weeks and lost more in rising
weeks. The coverage correction cut the newest state admission report's mean absolute error in 2025–26
from 22.7 admissions (as first published) to 15.3, against 15.7 with B7's trees. Its effect on forecast
WIS was mixed.

**5. Source experts**: ridge forecasters of admissions from ED share and from ILINet plus lab
positivity, mixed with Bes using equal, constant or adaptive weights. The weights were fitted on 31
archived 2025–26 weeks; the mixtures were evaluated on 10 October–28 November 2026 with the ten released
Bes checkpoints. Bes 0.1749, equal weights 0.2331, adaptive weights 0.2245 (28% worse than Bes). One
regularisation setting per expert.

## How far this goes

- Ideas 2, 3 and 5 were judged only on eight early-season dates with preliminary outcomes. That window
  contains no peak, which was the question that motivated the work. Seed intervals ignore the
  correlation between those dates.
- The flu search protocol (two held-out completed seasons with leak-free reporting errors, a 2023–24
  guard, a pre-registered margin, a peak-window check) existed and was not used, so nothing could be
  tuned without touching 2026–27. Each idea got one to four untuned settings.
- The baseline of record, masked candidate A, was never the comparator.
- Covariate training histories were mature while evaluation inputs were archived reports (a mismatch
  flagged but not fixed), which may explain why the covariates hurt Bes.
- Not built: a growth head inside the network, and training the admissions forecast itself on partial
  inputs. Both are tested on completed seasons in `experiments/flu-structure-20261207`.

Nothing here changed production.

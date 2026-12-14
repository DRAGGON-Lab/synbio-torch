# Phase 3 · Validation across biological replicates and prediction intervals

## Scope

Can the [Phase 2](../ensemble/README.md) improvement survive a change in
the measurement used for scoring? How often do prediction intervals cover
a single held-out measurement?

The [published study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6389444/)
contains three biological replicates. Searches for GSE108535, Urtecho and
independent remeasurement of the 10,898 variants did not identify a
separately collected cohort with matching categorical labels and outcome.
Other analyses that reuse these measurements cannot provide that evidence.
This is retrospective **within-study validation**. Earlier phases used
the three-replicate average. All three measurements have therefore
contributed to earlier analyses.

## Plan fixed before Phase 3 fitting

- Verify the three Phase 2 source hashes and reproduce all published
  averages. Use the same aggregation of the technical pair into biological
  replicate 1. Hold out biological replicates 1, 2 and 3 in turn. For each
  rotation, fit log10 of the raw mean of the other two measurements. Exclude
  the held-out replicate entirely from fitting and interval calibration.
- Permute the 10,898 variant positions with NumPy default_rng seed 3001,
  then array_split into four folds. In rotation k, test fold k, calibrate on
  (k+1) modulo 4 and fit on the other two folds in cyclic order. Repeat
  this schedule for each held-out replicate. Each variant gets one
  out-of-fold prediction per replicate. Comparators share all assignments.
- Freeze the Phase 2 fitting procedure at commit 9a1fb56. Compare seed 42
  with the equal log10 average of seeds 42–46. No hyperparameter selection.
- Primary endpoint is the arithmetic mean of the three paired changes
  in log10 predictive R², each computed over that replicate's out-of-fold
  predictions. Exclude only that replicate's zero outcomes from log-scale
  metrics. Retain all observations for raw metrics and interval coverage.
  Report the three comparisons separately, including raw and log errors.
- Estimate a descriptive 95% percentile interval for the primary change
  with 10,000 paired bootstrap draws (seed 3002). Resample variant indices,
  carrying all three measurements and both predictions together. Keep the
  fitted models fixed. This measures sensitivity to variant mix, conditional
  on these folds and replicates. Shared fits, prior exploration and just
  three replicates limit inference about new experiments.
- Estimate symmetric 90% and 95% log10 prediction intervals for each
  comparator from absolute errors on calibration rows. Compare calibration
  against the two-replicate mean with calibration against one of the two
  available measurements per row, chosen uniformly with a fixed independent
  RNG stream per rotation and shared by both models. Use order statistic
  ceil((n+1) × coverage) following [split conformal calibration](https://arxiv.org/abs/2107.07511).
  A zero calibration outcome gives an infinite residual. A zero test outcome
  misses every finite log interval. No pseudocount or clipping.
- Report coverage by replicate and pooled, mean log10 width, and numbers
  of zero outcomes. Calibrating on other replicates may violate exchangeability.
  Coverage is empirical. No calibration method is selected using test scores.

## Results

The plan is recorded in commit `0e6430e`. [Full metrics](../results/metrics/replicate_validation.json)
include sample counts, scores on both scales, interval coverage, fit
timings and provenance. Each of the 60 fits reached 300 iterations.
A repeat run on this machine produced a byte-identical prediction archive.

### Point predictions

Averaging the five fits improved log10 predictive R² on each held-out
replicate. The mean paired change was **+0.00659**, with a descriptive
95% paired bootstrap interval of **+0.00601 to +0.00718**.

| Held-out replicate | Positive rows | Seed 42 log10 R² | Ensemble log10 R² | Δ log10 R² | Seed 42 raw R² | Ensemble raw R² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 10,898 | .93446 | .94139 | +.00693 | .83074 | .88811 |
| 2 | 10,893 | .93333 | .94012 | +.00679 | .86542 | .89916 |
| 3 | 10,892 | .91906 | .92511 | +.00606 | .87260 | .89188 |
| Mean | | .92895 | .93554 | +.00659 | | |

Raw metrics use all 10,898 variants in each rotation. Replicate 1 averages
two technical measurements. Replicates 2 and 3 each use one measurement.
The outcome here is a held-out replicate, so these absolute scores answer
a different question from Phase 2's prediction of the published average.

### Prediction intervals

Coverage uses all 32,694 variant–replicate observations, including the
11 zero outcomes. The table reports coverage as a percentage and average
full interval width in log10 units. Each interval is centered on a
prediction. Exponentiating its endpoints preserves the coverage indicator.

| Calibration target | Model | Nominal | Rep 1 | Rep 2 | Rep 3 | Pooled | Width |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean | Seed 42 | 90 | 88.38 | 86.19 | 78.81 | 84.46 | .4280 |
| Mean | Ensemble | 90 | 88.77 | 85.26 | 78.07 | 84.03 | .3968 |
| Single | Seed 42 | 90 | 91.47 | 90.05 | 83.52 | 88.35 | .4850 |
| Single | Ensemble | 90 | 91.95 | 89.74 | 83.01 | 88.23 | .4559 |
| Mean | Seed 42 | 95 | 94.09 | 92.37 | 89.08 | 91.85 | .5509 |
| Mean | Ensemble | 95 | 94.45 | 92.10 | 88.35 | 91.63 | .5190 |
| Single | Seed 42 | 95 | 96.10 | 94.77 | 92.21 | 94.36 | .6197 |
| Single | Ensemble | 95 | 96.17 | 94.79 | 92.12 | 94.36 | .5917 |

Both models covered 30,850 of 32,694 observations at nominal 95% with
single-measurement calibration. Equal totals mask differences across
replicates. The ensemble's intervals were narrower on average. Calibrating
on an average of two measurements yielded still narrower intervals and
lower coverage, consistent with averaging reducing measurement variability.
All four pooled ensemble coverage estimates fell short of their nominal
levels. Replicate 3 had the largest shortfalls. These data do not identify
the cause or support a claim of reliable 95% coverage on a new experiment.

## Reproduction

From the repository root after the [initial setup](../README.md#run-from-the-repository-root)
and preparation of the variant table, run

```sh
uv run --no-sync python -m examples.benchmarks.urtecho2018.replicate_validation.validate
uv run --no-sync pytest tests/test_urtecho2018_replicate_validation.py
```

The command reuses the checksum-pinned [Phase 2 input tables](../results/metrics/ensemble/reliability.json).
Missing supporting tables are downloaded into `data/urtecho2018/`. For
offline operation cache all three files there. Existing Phase 1 and 2
predictions are never loaded. Use `--data` and `--output` to select other
directories. By default, fresh results go to `runs/urtecho2018/phase3/`.
Timings in the JSON will vary between runs.

In the ignored `validation.npz` archive, `names` gives variant order.
`biological` has shape (variant, replicate). `member_log10` has shape
(replicate, member, variant), in seed order 42–46. For fold k, `train_k`,
`cal_k` and `test_k` store disjoint variant indices. `fold` gives each
variant's test fold. The archive uses zero-based replicate and fold
indices. `cal_predictions_r_k` stores member predictions for calibration
rows. `single_r_k` stores the selection from the two remaining replicates
in original order, drawn using default_rng with seed [3003, r, k].
`radii` indexes held-out replicate, fold, model (seed 42, ensemble),
calibration target (mean, single) and nominal percentage (90, 95).

External validation would require a separately collected, compatible
measurement set and a frozen evaluation protocol before inspecting its
outcomes. Additional reshuffling of this library cannot supply that evidence.

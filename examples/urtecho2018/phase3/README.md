# Phase 3 · Validation across biological replicates and prediction intervals

## Scope

Can the [Phase 2](../phase2/README.md) improvement survive a change in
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

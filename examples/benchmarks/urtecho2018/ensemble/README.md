# Phase 2 · Does averaging five fits improve prediction?

## Pilot record

[Phase 1](../README.md) is frozen at `527aeca`. We kept the data, features,
log10 target, model, regularization, optimizer and iteration budget fixed.
The one change was to fit the network from five initializations (42–46)
and average predictions with equal weights **on the log10 scale**. For
raw scores we exponentiate the mean. The single-network comparator uses
seed 42 and is also the first ensemble member.

1. [Training-only validation](../results/metrics/ensemble/pilot_validation.json) used the original
   5,449 fitting rows. We shuffled their positions with NumPy default_rng
   seed 2018, then array_split into five folds. Each fold was predicted by
   five fits on the other four folds. Pooled log10 predictive R² was
   0.94425 for seed 42, 0.94839 averaged over the five individual scores
   and 0.95597 for averaged predictions. The ensemble beat seed 42 in
   every fold. Comparison with the average individual score is descriptive.
   Averaging predictions mathematically guarantees non-increasing squared
   error relative to the mean member error on the same observations.
2. [Original holdout](../results/metrics/ensemble/pilot_holdout.json) used the existing seed-42
   predictions and four additional fits on exactly the same fitting rows.
   We kept all five members. The 5,449 test observations had already been
   scored in Phase 1. This was an exploratory comparison.

| Pilot holdout | Seed 42 | Ensemble |
|---|---:|---:|
| Log10 R² | 0.95115 | 0.95731 |
| Log10 RMSE | 0.13121 | 0.12265 |
| Log10 MAE | 0.09485 | 0.08773 |
| Raw R² | 0.90066 | 0.91819 |
| Raw RMSE | 1.09474 | 0.99347 |
| Raw MAE | 0.36811 | 0.33805 |

The relative reduction in log10 mean squared error was 12.6%.
The paper's 0.955 came from an unknown split and scoring implementation.
Our comparison is against the reproduced network on matched rows.

## Evaluation plan fixed before repeated comparisons

- Draw 30 new 50/50 permutations of the measured library using NumPy
  default_rng seeds 1001–1030. Pair models on identical rows and ordering.
  Keep the five initializations and aggregation fixed. No selection or tuning.
- Primary endpoint is mean paired change in log10 predictive R² against
  seed 42. Report each split, wins, dispersion, range, and secondary raw
  and log10 errors. Distinguish predictive R² from squared Pearson r.
- Use percentile intervals with 10,000 paired bootstrap draws for the
  mean across random partitions, conditional on this fixed dataset and
  seed set. Separately resample paired test rows for the original pilot
  with the fitted predictions held fixed. Neither interval quantifies
  generalization to a new experimental dataset.
- Measure single-thread CPU time for fitting and predicting. Warm up
  once, rotate the execution order to balance member positions, and time
  the seed-42 member within the same run. Charge the ensemble for all five
  fits plus averaging. Exclude scoring and file I/O.
- Assess replicate agreement separately on the published library.
  Keep the original average as the only model target.

## Repeated comparison results

The [recorded paired scores and timing samples](../results/metrics/ensemble/paired_metrics.json) come
from 30 new partitions, each with 5,449 training and 5,449 test rows. The
plan and original pilot are recorded in commit `d4e49ba`. The table shows
means across splits. Δ equals ensemble minus seed 42. For errors, a
negative change means improvement.

| Held-out metric | Seed 42 | Ensemble | Mean Δ | 95% interval for mean Δ | Wins |
|---|---:|---:|---:|---:|---:|
| Log10 R² | .95008 | .95763 | +.00755 | +.00670 to +.00843 | 30/30 |
| Log10 RMSE | .13274 | .12234 | −.01040 | −.01155 to −.00929 | 30/30 |
| Log10 MAE | .09590 | .08703 | −.00887 | −.00979 to −.00799 | 30/30 |
| Raw R² | .88138 | .91081 | +.02944 | +.02433 to +.03462 | 29/30 |
| Raw RMSE | 1.15883 | 1.00609 | −.15275 | −.17703 to −.12824 | 29/30 |
| Raw MAE | .37604 | .33395 | −.04209 | −.04701 to −.03703 | 30/30 |

Log10 R² gains ranged from .00313 to .01247 (sample SD .00247).
Mean log10 squared error fell 15.1%, calculated from the mean of the
squared split RMSEs. On split 1010, raw R² fell .00230 and raw RMSE rose
.01153 even as raw MAE fell .00592. Averaging on the log scale can have
different effects after exponentiation.

The primary interval resamples the 30 paired split differences with
replacement (seed 2019). It measures uncertainty from drawing partitions
of this library with these five fixed initializations. Separately, for
the pilot, resampling 5,449 aligned test rows with replacement (seed 2018)
and recomputing both R² values gave a log10 Δ of +.00616 with a 95%
interval of +.00504 to +.00733. This assumes exchangeable rows and
conditions on the two fitted predictors. Both intervals use the 2.5th and
97.5th percentiles. Secondary intervals are descriptive. The same variants
recur across splits, so the study supplies no independent external validation.

All 150 timed member fits reached 300 iterations without retry. The median
time for fitting and predicting was 0.1725 s for seed 42 and 0.8595 s for
five serial fits plus averaging. The median paired ratio was 5.01×. Each
member occupied each timing position six times. The pilot replay and
one additional warm-up were excluded. These are elapsed times on one
arm64 Mac with one PyTorch thread. They include optimization and exclude
preprocessing, scoring and storage. They do not measure inference alone.
Five members use 1,605 parameters in total versus 321 for a single fit.

## Measurement reliability

The [replicate audit](../results/metrics/ensemble/reliability.json) used the two additional processed
tables from [GSE108535](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE108535)
and the aggregation order in [Promoter Expression Quantification](https://pmc.ncbi.nlm.nih.gov/articles/PMC6389444/).
It was run separately from the comparison. We restricted the join to
measured variant names, replacing underscores with hyphens in the two
`gourse_136fold_up` and `gourse_326fold_up` prefixes. The mapping sequence
column was ignored. Of 330,273 mapped keys for these variants, 299,943
had a count record. An NA contributes nothing to the sample sum. Ratios
use the per-variant sample totals. The first two technical measurements
are averaged before averaging the three biological measurements in raw
space. All 10,898 final means agreed with GEO (maximum absolute error
6.76 × 10⁻¹⁴ or less). The benchmark targets remain unchanged.

All raw comparisons include 10,898 variants. Five and six variants had a
zero in biological measurements 2 and 3 respectively. Log comparisons
use the same 10,887 fully positive rows for every pair without a pseudocount.

| Pair | Raw Pearson r² | Log10 Pearson r² | Log10 RMSE |
|---|---:|---:|---:|
| Technical 1a vs 1b | .92773 | .96424 | .10982 |
| Biological 1 vs 2 | .95898 | .96801 | .11557 |
| Biological 1 vs 3 | .94908 | .96617 | .14642 |
| Biological 2 vs 3 | .95126 | .95546 | .13905 |

The median within-variant sample SD across three log10 biological
measurements was .06439. The Figure 2 caption and Results describe the
reported .952 differently (technical versus biological replicates).
We cannot identify the precise published comparison. Replicate r² is
a squared correlation between measurements, whereas the benchmark scores
predictive R² against an average. These comparisons provide context for
measurement variability and cannot establish a prediction ceiling.

## Reproduce from the repository root

After the [Phase 1 setup](../README.md#run-from-the-repository-root), use
the prepared input and existing environment. The comparison regenerates
the primary split without reading old predictions or modifying Phase 1.

```sh
uv run --no-sync python -m examples.benchmarks.urtecho2018.ensemble.compare
uv run --no-sync python -m examples.benchmarks.urtecho2018.ensemble.reliability
uv run --no-sync pytest tests/test_urtecho2018.py tests/test_urtecho2018_ensemble.py
```

The audit downloads the two checksum-pinned tables into `data/urtecho2018/`
if absent. For offline use, place both files named in `reliability.json`
alongside the variant archive first. Both modules accept `--data` and
`--output`. They write to the ignored `runs/urtecho2018/phase2/` by default.
The JSON files here are frozen snapshots. Durations vary between runs.

The local `paired_predictions.npz` contains `names`, raw `observed`,
`member_seeds` and per-split arrays. With the archive loaded as `a`,
`a["names"][a["1001_test"]]` identifies the columns of `a["1001_predictions"]`.
Rows follow member seed order, with seed 42 first. Use their column means
for the ensemble. All stored predictions are log10. The pilot uses
`primary_train`, `primary_test` and `primary_predictions`. The
`validation_predictions` columns and `validation_fold` labels follow
`primary_train` order. No raw data, model weights or row-level output
are distributed with this report.

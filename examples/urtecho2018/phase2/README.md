# Phase 2 · Does averaging five fits improve prediction?

## Pilot record

[Phase 1](../README.md) is frozen at `527aeca`. We kept the data, features,
log10 target, model, regularization, optimizer and iteration budget fixed.
The one change was to fit the network from five initializations (42–46)
and average predictions with equal weights **on the log10 scale**. For
raw scores we exponentiate the mean. The single-network comparator uses
seed 42 and is also the first ensemble member.

1. [Training-only validation](pilot_validation.json) used the original
   5,449 fitting rows. We shuffled their positions with NumPy default_rng
   seed 2018, then array_split into five folds. Each fold was predicted by
   five fits on the other four folds. Pooled log10 predictive R² was
   0.94425 for seed 42, 0.94839 averaged over the five individual scores
   and 0.95597 for averaged predictions. The ensemble beat seed 42 in
   every fold. Comparison with the average individual score is descriptive.
   Averaging predictions mathematically guarantees non-increasing squared
   error relative to the mean member error on the same observations.
2. [Original holdout](pilot_holdout.json) used the existing seed-42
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

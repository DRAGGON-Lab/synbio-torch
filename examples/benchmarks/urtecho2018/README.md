# Urtecho 2018 | GSE108535

Protocol reproduction of [Urtecho et al., Biochemistry 58, 1539–1551](https://doi.org/10.1021/acs.biochem.7b01069)
(online 2018, issue 2019). This example uses categorical observations only.
The [genome-wide 2020 example](../urtecho2020/README.md) has different data, targets, and partitions.

The separate [Phase 2 evaluation](ensemble/README.md) compares five-network
averaging with this frozen baseline and audits measurement reliability.
[Phase 3](replicate_validation/README.md) holds out individual biological replicates
and measures how often prediction intervals cover a single measurement.

[Provenance](provenance.json) identifies the archived study and inputs. The original split and exact R settings remain
unavailable. The first experiment reproduces the protocol. The ensemble comparison and replicate validation are
SynBio-Torch extensions. The JSON snapshots in [results/metrics](results/metrics/) are frozen.
Individual predictions remain in the existing local `runs/urtecho2018/` directories.

## Evidence and choices fixed before fitting

- [Modeling and Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC6389444/#F4)
  specify a random half split, R stats 3.3.3 lm and aov, and the interaction
  between Minus35 and Minus10. [Supplement S5 and S6](https://doi.org/10.1021/acs.biochem.7b01069.s001)
  give the baseline comparisons and network diagram. I found no author
  scripts, seed or split file in the article, supplement, [GEO series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE108535)
  or searches of GitHub for Urtecho, GSE108535 and the processed filename.
- S6 labels I1–I30 in GEO column order. Comparing with the 35 distinct
  within-factor levels leaves noUP, 35T->C/33G->C/31C->G, ECK125137640,
  consensus10 and bg4427287:4427437 absent. We take those as references
  and use indicators in S6 order. This agrees with the [nnet formula interface](https://github.com/cran/nnet/blob/master/R/nnet.R)
  dropping the intercept from a treatment-coded model matrix. The labels
  support this inference but do not establish contrast settings or the lm coding.
- A and B fit RNA_exp_average directly. C and D fit log expression.
  A and C include all five main effects and an intercept. B and D add
  49 interaction columns. Use [sequential sums of squares](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/anova.lm.html)
  on D's fitting rows, dividing each reduction by centered total SS.
  Assume Minus35, Minus10, Spacer, UP_element, Background, then the interaction
  (R formula main effects first, within degree following Figure 4B).
  The chart orders bars by size within explained terms and does not establish formula order.
  Sum both core main effects and their interaction for the core share.
- S6 shows sigmoid hidden units, biases and a linear output. Modeling
  gives 300 iterations and decay 0.01. Use the [nnet defaults](https://stat.ethz.ch/R-manual/R-devel/library/nnet/html/nnet.html)
  for uniform initialization on [-0.7, 0.7] and the [source objective](https://github.com/cran/nnet/blob/master/src/nnet.c)
  of summed squared errors plus 0.01 times summed squared parameters including biases.
  PyTorch CPU float64 L-BFGS with strong Wolfe search approximates R full BFGS.
  RNG, convergence tests and sigmoid saturation (R clips outside ±15) differ.
- Figure 4 calls R² coefficient of determination but gives no scoring code.
  The scatter axes are logarithmic even for S5 A/B. They do not establish
  the scoring scale. Assume log10 for C, D and the network (consistent with
  Figure 3's scale and multiplicative variation). The base and network
  transform are unconfirmed. Base affects the penalized fit. Report both
  fit and original scales, without clipping or correction for retransformation.
- Use seed 42 for the primary split. For Figure 4D use ten repeated random
  holdouts at 5% and 10% through 90% in 10-point steps. Modeling describes
  resampling the training data and testing on its complement within training.
  Use the initial training half as the primary resampling pool. Also report
  a separate full-library interpretation because the figure and Results
  refer to proportions of the data. These are independent experiments with
  fixed settings. No model selection, validation, or reuse of fitted weights.

## Run from the repository root

```sh
uv sync --extra dev
uv run python -m examples.benchmarks.urtecho2018.prepare
uv run python -m examples.benchmarks.urtecho2018.reproduction.train
uv run python -m examples.benchmarks.urtecho2018.reproduction.evaluate
uv run pytest tests/test_urtecho2018.py
```

For offline preparation after dependency installation, replace the prepare
command with `uv run python -m examples.benchmarks.urtecho2018.prepare --local /path/to/GSE108535_sigma70_variant_data.txt.gz`.
Otherwise prepare uses the cached file or downloads it. To run only the
primary comparison, pass `--primary-only --output runs/urtecho2018/primary`
to train and the same `--output` argument to evaluate. Each run replaces
the artifacts in its output directory. The modules use NumPy, PyTorch and
httpx directly. They require neither R nor a sequence encoder.

On this Mac the repository's release build of `_sbol` failed to load
with a misaligned LINKEDIT string pool during full-suite collection.
`uv run maturin develop --offline` followed by `uv run --no-sync pytest`
worked with the local Cargo cache and existing optional dependencies.
The categorical benchmark itself does not import that extension.

### Input audit

The [GEO processed file](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE108nnn/GSE108535/suppl/GSE108535_sigma70_variant_data.txt.gz)
had compressed SHA-256 `f052b1e9983c13044848cba4c958667fe2c7f55f855e12f89216719bc74f7254`.
The seven space-delimited fields were `name UP_element Minus35 Spacer Minus10 Background RNA_exp_average`.
Every name matched the five labels joined with underscores. All 10,898 rows
were unique measured combinations, ranging from 0.0568874 to 34.9782.
None had missing values. The design has 12,288 possible combinations,
so 1,390 lack measurements here despite GEO's wording about all combinations.
The paper mentions 470 negative controls. No separate controls or control
indicator appear in this variant table. We use the processed averages as
supplied, without reprocessing barcode counts or imputing absent rows.

The parser rejects duplicate combinations, inconsistent names, unknown
levels (including possible controls), malformed rows and nonpositive or
nonfinite responses. An explicit NA response is recorded by name and excluded.
A different archive checksum or measured count triggers a warning. Review
the manifest before interpreting results for a changed file.

### Artifacts and audit trail

Both directories are ignored by git. Keep the original file local.

- `data/urtecho2018/` holds the original bytes, `manifest.json` and
  `splits.npz`. Keys ending in `_train` and `_test` index the archived
  `names` array in measured input order. Within each pool, shuffle with
  NumPy default_rng and take the nearest integer count (ties to even).
  Each split seed also initializes a fresh torch generator. Seeds 43–142
  cover the training-half experiment and 143–242 the full-library experiment,
  ordered by increasing fraction then draw. Draws overlap, unlike ordinary
  ten-fold CV with mutually exclusive test folds.
- `runs/urtecho2018/` holds `fits.json`, `predictions.npz` and
  `metrics.json`. The JSON includes source and assignment hashes, software
  versions, fit sizes, parameter counts, seeds, fit and prediction time
  in seconds, and the fitting-set ANOVA. Evaluation checks the prediction
  archive hash and computes each held-out score from the saved vectors.
  Predictive R² is one minus squared error sum divided by the held-out
  centered target sum of squares. Pearson r is the centered correlation,
  and r² squares that correlation. RMSE and MAE are root mean square and
  mean absolute errors on the indicated scale. Undefined correlations and
  constant-target R² return null. For log fits, raw predictions are 10 raised
  to the fitted value.
- To recover predictions by original identifier, use the key and model of
  any fit in the JSON. The stored observed values are raw, while each
  prediction vector is on that fit's declared scale.

```python
import numpy as np

with np.load("runs/urtecho2018/predictions.npz") as a:
    key, model = "primary", "D"
    ids = a["names"][a[key + "_test"]]
    predictions = dict(zip(ids, a[key + "_" + model], strict=True))
```

## Observed results

The [frozen Phase 1 metrics](results/metrics/reproduction.json) record all 205 fits,
including the 200 resampled scores, model settings, timings, ANOVA and
checksums for the source, partitions and predictions. The scores were
recomputed from the prediction archive before recording this snapshot.
New runs write to `runs/urtecho2018/` and leave the snapshot unchanged.

Primary test scores for seed 42, with 5,449 fitting and 5,449 test rows.
The comparison uses the assumed fit scale. Δ is measured minus published.

| Model | Scale | Paper R² | Measured R² | Δ | Pearson r² | Pearson r | RMSE | MAE | Parameters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | raw | .395 | .39551 | +.00051 | .39555 | .62893 | 2.70054 | 1.70650 | 31 |
| B | raw | .611 | .61538 | +.00438 | .61574 | .78469 | 2.15413 | 1.19949 | 80 |
| C | log10 | .596 | .59890 | +.00290 | .59933 | .77416 | .37596 | .30698 | 31 |
| D | log10 | .799 | .80269 | +.00369 | .80295 | .89607 | .26369 | .19391 | 80 |
| MLP | log10 | .955 | .95115 | −.00385 | .95115 | .97527 | .13121 | .09485 | 321 |

Raw R² for C, D and the MLP was .24812, .60204 and .90066 respectively.
D's fitting-set ANOVA gave **72.748%** core attribution versus **73.7%**
in Figure 4B (−0.952 percentage points). Minus35 accounted for 30.992%,
Minus10 for 22.542% and the interaction for 19.214%. Residual variation
was 19.302%. Split variation and term order can change these shares in
an incomplete factorial design. Held-out R² measures a different quantity.

### Fraction experiment

Mean log10 predictive R² ± sample SD over ten draws. Parentheses give
fitting and test counts. S5D shows one 5% example and Figure 4C one 50%
split. The paper does not identify the exact aggregate behind the 20% value.

| Fraction | Published R² | Within training half | Full library |
|---|---:|---:|---:|
| 5% | .803 (S5D) | .5740 ± .0659 (272 / 5,177) | .8112 ± .0332 (545 / 10,353) |
| 20% | .942 | .9095 ± .0119 (1,090 / 4,359) | .9406 ± .0036 (2,180 / 8,718) |
| 50% | .955 (4C) | .9406 ± .0042 (2,724 / 2,725) | .9498 ± .0032 (5,449 / 5,449) |

At 20%, the differences are −.0325 and −.0014. The full-pool scores are
closer to the reported values, especially at small fractions where the
number of fitting observations doubles. This agreement cannot identify
the authors' pool, scaling or splits. The two pools overlap and the SDs
describe variation across draws, not independent uncertainty estimates.

This run used macOS arm64, Python 3.12.16, NumPy 2.4.6, PyTorch 2.12.0
and one PyTorch CPU thread. All 201 network fits reached 300 iterations.
The summed fit and prediction time for 205 fits was about 34 seconds,
excluding preparation, ANOVA and scoring. Library versions, CPU math and
optimizer trajectories can affect results. A repeat primary run on this
machine produced identical prediction arrays. Exact R parity remains unverified.

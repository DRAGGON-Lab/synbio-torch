# Höllerer 2020 · SAPIENs

This example implements retrospective probabilistic regression on the
[Höllerer et al. reporter dataset](https://doi.org/10.1038/s41467-020-17222-4).
**Status** — the original split and both network shapes have been verified.
CPU smoke tests and a synthetic compute probe have run. No PyTorch member
has been trained on the experimental observations or scored on their test
partition in this implementation report.

## Historical comparison

| Source | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Published single ResNet | .914832 | .044504 | .077305 |
| Published SAPIENs, ten members | .926539 | .039483 | .071795 |
| Archived SynBio-Torch character transformer | .905551 | .047832 | — |
| Archived SynBio-Torch k-mer transformer | .917961 | .042872 | — |
| Archived SynBio-Torch DNABERT-2 | .890380 | .053978 | — |
| This PyTorch implementation, one / five / ten | Pending | Pending | Pending |

Sources are [Figure 4b data](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/data/sourcedata_folder/Fig4b.txt)
and [existing test metrics](../hollerer_test_metrics.json). These scores
are references only. The archived deterministic models use a different
validation assignment and the same test partition. The paper's single
ResNet comparison involved a separate search. Neither first member
diagnostic is known to be the particular network behind that reference.

## Run from the repository root

Use the repository's Python and Rust setup. SciPy provides the regularized
incomplete beta function for CDF evaluation through the dev extra.
There is no TensorFlow or Keras dependency.

```sh
uv sync --locked --extra dev
uv run --no-sync pytest tests/test_hollerer_sapiens.py
```

### Smoke

```sh
uv run --no-sync python -m examples.hollerer_sapiens.train --mode smoke --members 10 --output runs/hollerer_sapiens/check
uv run --no-sync python -m examples.hollerer_sapiens.evaluate runs/hollerer_sapiens/check
```

Smoke runs on one CPU thread with 32/12/16 synthetic continuous numeric
tensors, synthetic labels including both endpoints, 8/16 channels, batches
of eight and two epochs. It checks the complete interface including shared
epoch selection, serialization and mixture evaluation. Fixture scores have
no scientific interpretation. With no arguments the trainer runs a
one-member smoke test. Training refuses to overwrite nonempty directories.

### Input verification and cost probe

```sh
uv run --no-sync python -m examples.hollerer_sapiens.data
uv run --no-sync python -m examples.hollerer_sapiens.estimate
```

The first command verifies the published dataset, downloading only missing
arrays. The second times both full-size models on numerical fixtures alone.
The real run requires no additional preprocessing.

### Reproduction · expensive, opt in separately

The following commands describe a future full run. Start it only after
allocating compute. The example uses one device for the whole group.

```sh
uv run --no-sync python -m examples.hollerer_sapiens.train --mode reproduction --members 10 --output runs/hollerer_sapiens/full
uv run --no-sync python -m examples.hollerer_sapiens.evaluate runs/hollerer_sapiens/full
```

To train a smaller comparison, substitute `--members 1` or `--members 5`,
choose `--architecture 1` or `--architecture 2` and supply a fresh output
directory to both commands. A ten-member run includes both architectures
and keeps separate single and five-member diagnostics for each, so these
additional runs are unnecessary after a full run. Reproduction defaults
to SynBio-Torch device selection. Override with `--device cpu`,
`--device cuda` or `--device mps`. Only CPU was tested here.

## Data provenance and recovery of Split0

The [manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC7363850/) defines
IFP as the integral of a generalized logistic fit to the flipping profile
from 0 through 480 minutes divided by 480 minutes. It is a bounded
translation-initiation proxy. The example consumes the published float64
targets directly. It does not fit curves or process raw reads.

The [current upstream files](https://github.com/BorgwardtLab/SAPIENs/tree/316a562e85379b03ba3bea8f5149391f59c581ed/data)
combine training and validation despite scripts that expect separate
files. The separate 5,000-row samples are insufficient to recover the
full assignments. An [earlier release](https://github.com/BorgwardtLab/SAPIENs/tree/b02d9bb1d1a09310a992d044eae47e252beab5d3/data)
contains both complete partitions. We fetched those four earlier files
for the audit and compared their concatenations element by element with
the current sequence and target arrays. Both matched exactly. On every
run, the first 248,451 rows and the remaining rows are serialized in memory
and checked against all four earlier NPY file hashes. No additional download
of the historical data is necessary.

| Partition | Observations | Exact zeros | Exact ones |
|---|---:|---:|---:|
| Training | 248,451 | 12,432 | 167 |
| Validation | 27,398 | 1,386 | 22 |
| Test | 27,654 | 1,314 | 14 |

All 303,503 strings were unique, of length 17 and within the four-symbol
alphabet. All labels were finite and in [0,1]. The test labels also
matched all three archived `y_true` arrays in order after conversion
to their stored float32 precision. Duplicate observations,
overlap, invalid values, incorrect lengths or a hash mismatch stop the run.
The source arrays contain no separate ID column. The example retains
the [existing preparation helper](../prepare_hollerer_rbs.py)'s positional
IDs `rbs_tv_i` and `rbs_test_i` and its pinned download cache under
`data/hollerer_rbs/`. It never rewrites the deterministic CSV or changes
its seed-42 10% validation rule. Place the four original files there for
offline use. [Verified manifest](verified_manifest.json) records URLs,
hashes, the split boundary and a fingerprint which includes provenance.

### Source and licensing audit

- [SAPIENs code](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/code/LICENSE.md)
  carries a BSD 3-Clause notice from Laetitia Papaxanthos. This is an
  independent PyTorch implementation. The upstream notebook and headers
  of the two seed-10 HDF5 models were inspected as references. No upstream
  code or weights are bundled or executed.
- The [ML-ready data and figure source files](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/data/LICENSE.md)
  are credited to Laetitia Papaxanthos under CC BY-NC-ND 4.0.
  [uASPIre's processed tables](https://github.com/JeschekLab/uASPIre/tree/ea7bb19e57ae24ac65c70fd149ffda852942f588/RBS_data)
  have a separate CC BY-NC-ND 4.0 notice from Simon Höllerer, ETH Zurich.
  Their documentation was consulted. Neither these tables nor the
  upstream NGS pipeline are required. Keep the original data, transformed
  arrays and row-level archives local. See the [license terms](https://creativecommons.org/licenses/by-nc-nd/4.0/).

## Method comparison

The [supplement including the ML annex](https://pmc-oa-opendata.s3.amazonaws.com/PMC7363850.1/41467_2020_17222_MOESM2_ESM.pdf),
[training scripts](https://github.com/BorgwardtLab/SAPIENs/tree/316a562e85379b03ba3bea8f5149391f59c581ed/code/training)
and [trained model notebook and weights](https://github.com/BorgwardtLab/SAPIENs/tree/316a562e85379b03ba3bea8f5149391f59c581ed/code/trained_model)
were inspected before implementation. Where descriptions differ we follow
the executable defaults and archived model metadata.

| Aspect | Upstream evidence and PyTorch implementation |
|---|---|
| Representation | `data_preprocess.py` and `utils.py` use one-hot A,T,C,G. Keras [B,17,4] becomes PyTorch [B,4,17]. No learned embedding, special token or pooling. Transpose back before flattening. |
| Residual path | `resnet_model.py` uses three two-convolution blocks with biases, stride 1, normalization after each convolution, LeakyReLU after the first and after addition. First shortcut projects 4 channels via a normalized 1-wide convolution. Later shortcuts are identities. |
| Configurations | `utils_model.py` sets 64 channels, kernels (9,1), Adam LR .01 for model 1 and 512 channels, kernels (10,1), LR .001 for model 2. SAME padding is explicit left/right (4,4) and (4,5) respectively. |
| Output | Two separate 64-unit dense layers each use batch normalization and LeakyReLU, then separate scalar affine outputs with Softplus plus 1e−9. Output [B,2] holds positive alpha and beta. |
| Defaults | Archived seed-10 models confirm Glorot uniform kernels, zero biases, normalization epsilon .001, moving-average retention .99 (PyTorch update .01) and LeakyReLU slope .3. The annex Figure 16 illustration uses .01. PyTorch running variance updates and RNG streams can differ. |
| Objective | Mean negative Beta log density plus 1e−6 times the sum of squared convolution and hidden dense kernels, including shortcut kernels. Biases, normalization parameters and scalar output kernels are excluded. Only the density calculation clips targets to [1e−6,1−1e−6]. |
| Optimization | `run_resnet.py` uses Keras Adam. PyTorch Adam uses the archived betas (.9,.999) and epsilon 1e−7 with no optimizer weight decay or LR schedule. Framework epsilon placement, floating-point reductions and batch shuffling can differ. Float32 training and float64 evaluation. |
| Randomness | `main.sh` lists 10,20,30,40,50 per configuration. Use a dedicated shuffled loader generator per seed and torch initialization seed +10, following the upstream TensorFlow offset. No bitwise cross-framework parity claim. |
| Selection | `results_postprocess.py` and `utils.py` select the first maximum validation R² for the ensemble mean. Each group gets one shared epoch. The paper mentions 150 epochs for comparisons and 300 for the final run. We use the released 60 evaluations every 5 epochs, batch 512. The notebook loads index 52 (epoch 265 by zero-based script indexing). We never force that epoch. |
| Test isolation | Upstream saves test predictions periodically. Here test outcomes enter only integrity checks and post-selection evaluation. No test calibration, search or checkpoint choice. The local loop uses PyTorch loaders, SynBio-Torch seeding and device selection. The core Trainer's AdamW schedule and single-model checkpoints cannot implement these shared decisions directly. Core MSE behavior is unchanged. |

### Evaluation and uncertainty

Each member predicts a Beta distribution. Members align by ID before
aggregation. The [M,B,2] mixture uses equal weights. Its predictive mean
is the average component mean. Total variance is mean component variance
plus population variance of component means. Its square root is the
reported uncertainty. These terms describe within-model spread and
between-model disagreement, without uniquely identifying sources of noise.

The primary point metrics match Figure 4b on unmodified IFP values.
R² is one minus residual SS divided by centered test SS. The twofold
fraction uses inclusive bounds from half to twice the observed value.
MAE and RMSE are in IFP units. Added 95% percentile intervals resample
test rows jointly with predictions 2,000 times (seed 0), conditional on
the fitted models.

The ML annex section 11 describes intervals derived from mixture variance
but leaves their endpoints underspecified. Supplementary Figure 15e reports
binned MAE. This implementation adds **equal-tailed mixture intervals**
and the per-observation Pearson correlation of total SD with absolute
error. These are diagnostic extensions to Figures 4f and S15e.
The evaluator averages component CDFs using SciPy's
[regularized incomplete beta](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.betainc.html)
and inverts by 42 bisection steps. Coverage uses the CDF at the unaltered
observation to avoid quantile rounding. Exact 0 and 1 miss finite central
intervals below 100%. Reported clipped NLL uses log-sum-exp across component
densities. A continuous Beta has no endpoint mass. This score depends on
the chosen clipping convention. We never fit a single Beta to the mixture.

### Archives

The ignored run directory contains `config.resolved.json`, `run.json`,
group checkpoints, `metrics.json` and per-group prediction NPZ files.
Each best group links member indices to configuration, seed, parameter
count and timing. Checkpoints include the shared epoch, validation score,
criterion, fingerprint and member states. Evaluation verifies the hash,
selection and membership before restoring. These are evaluation snapshots,
without optimizer restart state. NPZ fields include `ids`, unchanged
`observed`, aligned `parameters`, `mean`, `within`, `between`, `total`, `std`,
`levels`, `lower`, `upper` and `covered`. Published, archived and measured
values have distinct JSON keys in reproduction mode.

## Outstanding compute

[Short CPU probe](cpu_estimate.json) on arm64 macOS, PyTorch 2.12.0,
four CPU threads, one warm-up and three timed optimizer steps per
architecture with synthetic batch size 512. These figures extrapolate
the median step time by 300 × 248,451 / 512. They exclude data loading,
validation, checkpointing and evaluation.

| Architecture | Parameters | Median step | Estimated hours per member |
|---|---:|---:|---:|
| 1 | 229,698 | 0.170 s | 6.9 |
| 2 | 7,177,218 | 5.300 s | 214.3 |

Five fits of each would take roughly 1,106 CPU hours (46 days) serially
at those rates. This is a sizing estimate, not a measured training run.
The ten-member loop keeps all model and Adam states resident and steps
one member at a time. Float32 parameters, gradients and two Adam buffers
alone take about 565 MiB, before activations, workspaces and input batches.
The five best-group checkpoint files need about 311 MiB in total, plus
temporary save space. GPU throughput and peak memory remain unmeasured.

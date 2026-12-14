# Höllerer 2020 · Expression prediction

[Höllerer et al., Nature Communications 11, 3551](https://doi.org/10.1038/s41467-020-17222-4)
report an integrated flipping profile (IFP) between 0 and 1. The two experiments share
the same 27,654 held-out measurements. The historical transformers use a seeded validation split.
The [SAPIENs reproduction](sapiens/README.md) uses the recovered Split0 assignment.

## Compare the completed experiments

Run from the repository root. The default comparison reads only the checked-in summaries and
historical transformer archives. It needs no network, training or private SAPIENs files.

```sh
uv sync --locked --extra dev
uv run python -m examples.benchmarks.hollerer2020.compare
```

To verify an existing **full** run against its five prediction archives, use the command below.
It checks identifiers, labels, mixture moments, point scores, interval widths and coverage.
It writes aggregate reports to a separate directory. The run itself is read-only.

```sh
uv run python -m examples.benchmarks.hollerer2020.compare \
  --run runs/hollerer_sapiens/full --output runs/hollerer_sapiens/comparison
```

See [the study guide](sapiens/README.md#run-from-the-repository-root) for offline smoke tests,
data checks and the optional full experiment. Keep new prediction archives and checkpoints local.

## Test scores on the original IFP scale

| Source | Model | R² | MAE | RMSE |
|---|---|---:|---:|---:|
| paper | Ridge Reg. | 0.677936 | 0.117872 | 0.150328 |
| paper | k-NN | 0.737934 | 0.103204 | 0.135605 |
| paper | Random Forest | 0.834949 | 0.074911 | 0.107616 |
| paper | GTB | 0.892954 | 0.065706 | 0.087499 |
| paper | ResNet | 0.914832 | 0.044504 | 0.077305 |
| paper | SAPIENs | 0.926539 | 0.039483 | 0.071795 |
| archive | char (from scratch) | 0.905551 | 0.047832 | 0.081408 |
| archive | k-mer (from scratch) | 0.917961 | 0.042872 | 0.075871 |
| archive | DNABERT-2 (fine-tuned) | 0.890380 | 0.053978 | 0.087703 |
| reproduction | Single A | 0.910754 | 0.045805 | 0.079134 |
| reproduction | Single B | 0.916094 | 0.043940 | 0.076730 |
| reproduction | Five A | 0.924187 | 0.041635 | 0.072936 |
| reproduction | Five B | 0.924084 | 0.040412 | 0.072985 |
| reproduction | Ten combined | 0.927358 | 0.039346 | 0.071394 |

The [paper values](results/metrics/published.json) come from the authors'
[Figure 4b data](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/data/sourcedata_folder/Fig4b.txt).
Archive rows use the existing [transformer metrics](results/metrics/transformers.json) and RMSE calculated
from their saved float32 observations and predictions. Reproduction rows are from the
[completed PyTorch run](results/metrics/sapiens.json) at commit
[32b9e01](https://github.com/DRAGGON-Lab/synbio-torch/commit/32b9e0145bdc5737a0a53aceace8e622c17d1b1f)
before moving the code. This snapshot records the original file hashes, environment and validation selections.
Row-level filenames refer to that local run. Duplicated reference sections are omitted.
The [comparison JSON](results/comparison.json) separates the three evidence sources.

The ten-member model reached R² 0.927358 and MAE 0.039346, matching the article's rounded
0.927 and 0.039. Test-row bootstrap 95% intervals were 0.922247–0.931820 and 0.038641–0.040076,
respectively. These intervals condition on the trained ensemble and do not establish superiority.
The strongest archived single model by R² was the k-mer transformer. Training budgets and validation
assignments differ. No comparable runtime measurement was available for the archived transformers.

## Calibration

![Coverage errors across nominal levels](results/figures/calibration.svg)

| Group | Mean absolute gap (pp) | 90% coverage | 95% coverage | 95% width | Clipped NLL |
|---|---:|---:|---:|---:|---:|
| Paper SAPIENs | 0.63 | 89.94% | — | — | — |
| Single A | 2.66 | 85.30% | 88.56% | 0.20653 | −1.196 |
| Single B | 27.18 | 47.22% | 54.13% | 0.07377 | 8.533 |
| Five A | 10.25 | 89.92% | 91.60% | 0.24368 | −1.579 |
| Five B | 15.46 | 65.38% | 71.31% | 0.10156 | 5.070 |
| Ten combined | 0.94 | 87.06% | 89.93% | 0.20411 | −1.643 |

The [audit](results/metrics/calibration.json) averages absolute deviations from nominal coverage at
10%, 20%, …, 90%, in percentage points. The [published curve](https://github.com/BorgwardtLab/SAPIENs/blob/316a562e85379b03ba3bea8f5149391f59c581ed/data/sourcedata_folder/Fig4f.txt)
does not include 95%. The paper describes variance-based intervals without specifying their exact construction.
Our equal-tailed Beta mixture intervals are an additional diagnostic. Widths are in IFP units.
Only density scoring clips endpoint labels.

Of 2,784 misses at 95% for the combined ensemble, 1,314 observations were exactly zero and 14 exactly one.
They are recorded measurements. The authors' [supplement, Algorithm 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC7363850.1/41467_2020_17222_MOESM2_ESM.pdf)
handles constant profiles explicitly. No finite central Beta interval below 100% includes these endpoints.
Coverage on the 26,326 interior rows alone was 94.47%. The primary scores retain every test row.
The combined ensemble reproduced the headline point scores. Exact calibration parity remains unresolved.

## Resource record

The experiment ran for 45,661 seconds (12 h 41 min) on Apple Silicon MPS, PyTorch 2.12.0,
Python 3.12.16. Evaluation took 92 seconds. Validation selected epoch 300 for the combined group.
All ten models shared a single device. Earlier CPU estimates are separate from these timings.
See [dataset provenance](provenance.json) and [licence notes](sapiens/README.md#source-and-licensing-audit).

## Historical transformer workflow

The configuration sweep on the Höllerer et al. *E. coli* RBS dataset. All three
variants share one corpus, task, and the published held-out split; they differ
only in the tokenizer and model blocks.

```bash
# 1. download the SAPIENs arrays (pinned commit) and build the split CSV
python examples/benchmarks/hollerer2020/prepare.py
# 2. build a Triton-free DNABERT-2 copy (needed on Apple Silicon / CPU)
python examples/shared/prepare_dnabert2.py
# 3. train the three sweep variants
synbiotorch train examples/benchmarks/hollerer2020/transformers/configs/hollerer_scratch_char.yaml
synbiotorch train examples/benchmarks/hollerer2020/transformers/configs/hollerer_scratch_kmer.yaml
synbiotorch train examples/benchmarks/hollerer2020/transformers/configs/hollerer_finetune_dnabert2.yaml
# 4. score on the fixed test split, archive metrics + predictions, write the figure
env -u VIRTUAL_ENV uv run --with matplotlib python examples/benchmarks/hollerer2020/transformers/evaluate.py \
    --out ../research/synbio-torch/figures/rbs_scatter.pdf
```

Step 4 scores each run on the exact SAPIENs test partition (`split == "test"`,
27,654 variants) and writes:

- [`results/metrics/transformers.json`](results/metrics/transformers.json) — the held-out test
  R², MAE, and bootstrap CI for each variant (the source of the paper's Table 1),
- `results/predictions/transformers/<run>.npz` — per-variant measured and predicted values.

These held-out **test** metrics are distinct from the **validation** metrics in
each run's `runs/<run>/final_metrics.json`.

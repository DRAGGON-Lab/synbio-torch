# Höllerer RBS demonstration (2020)

Run the commands from the repository root.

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

# Tutorials

Run these commands from the repository root.

## Quickstart (offline)

Train a graph transformer on synthetic SBOL data — no external services or
downloads, runs in seconds:

```bash
python examples/tutorials/quickstart.py
```

## Example configs

Run any config with the CLI:

```bash
synbiotorch train examples/tutorials/configs/<name>.yaml
```

| Config | Task | Data | Prerequisites |
|--------|------|------|---------------|
| [`train_graph.yaml`](configs/train_graph.yaml) | Graph transformer regression | synthetic | `WANDB_API_KEY` (or set `wandb.enabled: false`) |
| [`finetune_structure_aware.yaml`](configs/finetune_structure_aware.yaml) | Structure-aware regression (from scratch) | synthetic | `WANDB_API_KEY` (or set `wandb.enabled: false`) |
| [`pretrain_mlm.yaml`](configs/pretrain_mlm.yaml) | From-scratch MLM pretraining | sbol-db | a running sbol-db at `base_url` |
| [`pretrain_titans.yaml`](configs/pretrain_titans.yaml) | TITANS MAC causal pretraining | genomic FASTA | replace `corpus.path` with a long-sequence FASTA |
| [`finetune_expression.yaml`](configs/finetune_expression.yaml) | Frozen DNABERT-2 → regression | sbol-db | a running sbol-db, plus DNABERT-2 (Linux/GPU — see [backbones](../../docs/backbones.md)) |
| [`finetune_protein.yaml`](configs/finetune_protein.yaml) | Protein regression (from scratch) | [`data/protein_activity.csv`](data/protein_activity.csv) | none — runs offline |
| [`benchmark_dna_classification.yaml`](configs/benchmark_dna_classification.yaml) | DNA sequence classification | [`data/promoter_strength.csv`](data/promoter_strength.csv) | DNABERT-2 from the hub (network) |
| [`ingest_genbank.yaml`](configs/ingest_genbank.yaml) | Import GenBank to the Parquet cache | [`data/demo_tu.gb`](data/demo_tu.gb) | none — runs offline |

The `synthetic` and CSV configs are the quickest way to see the full pipeline end
to end. To point a config at your own data, change the `corpus` section (see
[configuration](../../docs/configuration.md) and [data sources](../../docs/data.md)).

## TITANS

The domain-neutral TITANS systems probe needs no corpus download. It exercises
the immutable mmap stream store, stateful training, validation, and exact
represented-unit BPB reporting:

```bash
uv run python examples/tutorials/titans_systems_probe.py --tokens-per-stream 4096 --steps 10
```

The synthetic [TITANS experiment](experiments/titans_methodological_inquiry.yaml)
compares two MAC variants and three memory modes across two seeds. Preview the
12 runs, then select all three memory modes for one variant and seed.

```bash
spec=examples/tutorials/experiments/titans_methodological_inquiry.yaml
uv run synbiotorch experiment show "$spec" --summary
uv run synbiotorch experiment run "$spec" --where variant=gated_mac --where seed=42
```

See [TITANS](../../docs/titans.md) for the block definitions and
[experiments](../../docs/experiments.md) for paired contrasts and run IDs.

## GenBank and SBOL

GenBank and SBOL are parsed in-process by the native sbol-rs binding — no external
tool. Import a GenBank file to the Parquet cache with:

```bash
synbiotorch ingest examples/tutorials/configs/ingest_genbank.yaml
```

Point `corpus.path` at a directory of `.gb`/`.gbk` (or `.ttl`/`.xml` for SBOL)
files to build a real corpus; `corpus.namespace` roots the imported identities.

## Weights & Biases

The two synthetic configs have `wandb.enabled: true`. Put `WANDB_API_KEY` in a
`.env` at the repo root and run both:

```bash
python examples/tutorials/run_wandb_examples.py
```

The runner loads the key from `.env`, trains each config online, and prints the
project workspace URL. To run without an account, set `wandb.enabled: false` (or
`wandb.mode: offline`) in the config.

To refresh the screenshots in the top-level README, capture these panels from
each run and save them as `docs/images/wandb_train_graph.png` and
`docs/images/wandb_structure_aware.png`:

- `train/step_loss` (per-step training loss)
- `val/loss` and `val/r2` (per-epoch validation)
- optionally a `gradients/*` histogram (logged by `watch_model`)

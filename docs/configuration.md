# Configuration reference

Build a `RunConfig` in Python or load one from YAML. Both paths validate the
same fields and write `<output_dir>/config.resolved.yaml` when training starts.

Use `synbiotorch.config` for shared settings and `synbiotorch.models.titans`
for the TITANS architecture. The architecture constructor supplies the
`family` tag automatically.

```python
import synbiotorch as sbt
from synbiotorch import config
from synbiotorch.models import titans

run = sbt.RunConfig(
    corpus=config.Corpus(source="synthetic", n=16),
    tokenizer=config.Tokenizer(kind="nonoverlap_kmer", k=1),
    model=config.Model(
        hidden_size=8,
        arch=titans.Arch(variant="gated_mac", num_layers=1, num_attention_heads=2, segment_length=8),
    ),
    task=config.Task(kind="causal"),
    stream=config.Stream(memory_mode="adaptive", gradient_horizon=2),
    train=config.Train(batch_size=2, max_steps=2, amp=False, precision="fp32"),
)
```

To load a file, use `sbt.RunConfig.from_yaml("examples/tutorials/configs/train_graph.yaml")`.
The original names such as `config.ModelConfig` and `config.TitansArch` refer
to the same classes as `config.Model` and `titans.Arch`. Existing YAML files
keep the same field names.

## Top level

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `seed` | int | `42` | Seeds Python, NumPy, and torch; also seeds the split. |
| `output_dir` | str | `runs/default` | Resolved config, `metrics.jsonl`, `best.pt`, `final_metrics.json` (and `backbone/` for MLM) are written here. |
| `streaming` | bool | `false` | Stream the corpus from sharded Parquet instead of loading it into RAM. Requires `splits.strategy: hash` and `train.max_steps`. Sequence/MLM modalities only (not graph). |
| `corpus` | object | — | **Required.** Where training data comes from. |
| `tokenizer` | object | defaults | Sequence tokenization (ignored by the graph encoder). |
| `encoder` | object | defaults | Input modality. |
| `model` | object | defaults | Backbone + architecture. |
| `task` | object | defaults | Training objective. |
| `packing` | object | defaults | Token packing for LM pretraining (off by default). |
| `stream` | object | defaults | Ordered, identity-preserving execution for stateful models (off by default). Distinct from generic Parquet `streaming`. |
| `splits` | object | defaults | Train/val/test partitioning. |
| `train` | object | defaults | Optimization loop. |
| `wandb` | object | defaults | Weights & Biases tracking (disabled by default). |

## `corpus`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `source` | `fasta` \| `sbol` \| `genbank` \| `table` \| `synthetic` \| `sbol_db` | `synthetic` | Data source. |
| `base_url` | str | `null` | sbol-db base URL. **Required** when `source: sbol_db`. |
| `username` / `password` | str | `null` | Optional basic auth for sbol-db. |
| `record_class` | str | `null` | Filter to one SBOL class IRI (e.g. `http://sbols.org/v3#Sequence`). |
| `role` | str | `null` | Filter to one role IRI (e.g. a Sequence Ontology term). |
| `document_id` | str | `null` | Filter to one source document. |
| `path` | str | `null` | File or directory. **Required** for `fasta`/`sbol`/`genbank`/`table`. |
| `namespace` | str | `null` | Roots identities for GenBank import and the SBOL2→3 upgrade. **Required** when `source: genbank`. |
| `alphabet` | `auto` \| `dna` \| `rna` \| `protein` | `auto` | FASTA/table alphabet; `auto` detects from sequence content. |
| `sequence_column` | str | `null` | Table column holding the sequence. **Required** when `source: table`. |
| `label_column` | str | `null` | Table column holding the numeric label. |
| `id_column` | str | `null` | Table column holding the record id (else `<file>:<row>`). |
| `n` | int | `64` | Number of components when `source: synthetic`. |
| `synthetic_seed` | int | `0` | Seed for the synthetic generator. |
| `label_key` | str | `null` | Where the supervised label comes from: an sbol-db predicate local-name, a FASTA header `key=value`, or an SBOL annotation predicate. `null` means unlabeled (pretraining). For the synthetic source, any non-null value enables labels. |
| `cache_dir` | str | `.synbiotorch_cache` | Where the materialized Parquet corpus is stored. |
| `shard_size` | int | `50000` | Rows per Parquet shard. Sharding keeps materializing and streaming memory-bounded for a corpus larger than RAM. |

See [data.md](data.md) for the corpus sources in depth.

## `tokenizer`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `kind` | `hf` \| `kmer` \| `nonoverlap_kmer` \| `char` | `hf` | `nonoverlap_kmer` is the lossless fixed-vocabulary tokenizer used by TITANS; canonical chunks use one token and ambiguous/trailing bases fall back individually. |
| `k` | int | `6` | k-mer size (`kmer` only). |
| `stride` | int | `1` | k-mer stride (`kmer` only). |
| `max_length` | int | `512` | Max tokens per sequence. |
| `model_name` | str | `zhihan1996/DNABERT-2-117M` | Hub id for the `hf` tokenizer. |
| `alphabet` | `dna` \| `protein` | `dna` | Character alphabet (`char` only): nucleotide or amino acids. |

## `encoder`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `kind` | `sequence` \| `structure_aware` \| `graph` | `sequence` | Input modality. |
| `roles` | list[str] | `null` | `structure_aware`: role IRIs that get dedicated boundary markers. `null` falls back to a default Sequence Ontology set (promoter/RBS/CDS/terminator). |
| `mark_orientation` | bool | `true` | `structure_aware`: emit a marker for reverse-complement features. |

## `model`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `backbone` | str | `zhihan1996/DNABERT-2-117M` | Hub id **or** local path to a saved backbone (e.g. from an MLM run). Used when `from_scratch: false`. |
| `hidden_size` | int | `768` | Hidden width; for graphs must be divisible by `arch.num_attention_heads`. |
| `dropout` | float | `0.1` | Head dropout. |
| `from_scratch` | bool | `false` | Build an untrained encoder from `arch` instead of loading pretrained weights. **Transformer only** — the other families have no pretrained weights, so they are always built from `arch` and omit this. |
| `arch` | object | defaults | Architecture, discriminated by `arch.family`. |

| Field | `transformer` | `conv` | `graph` | `titans` |
|-------|---------------|--------|---------|----------|
| `dropout` | yes | yes | yes | n/a |
| `from_scratch` | yes | implied | implied | implied |
| `backbone` | yes | n/a | n/a | n/a |
| `hidden_size` | yes | n/a — width comes from `arch.channels` | yes | yes |

The resolved TITANS model omits `backbone` and `dropout`. Setting a non-default
value for either field raises `ConfigError`.

### `model.arch`

A tagged union on `family`. Configs written before the union omit the tag and
default to `transformer`, except under `encoder.kind: graph`, which defaults to
`graph` — so existing configs keep working untouched.

#### `family: transformer`

`model_type` selects any HuggingFace architecture — `bert`/`modernbert` for MLM,
`gpt2`/`gpt_neox`/`llama` for causal. Only transformer models support `mlm` and token packing.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `family` | `transformer` | `transformer` | |
| `model_type` | str | `bert` | HuggingFace architecture id. RoPE types (`modernbert`, `gpt_neox`, `llama`) extrapolate past `max_position_embeddings`; absolute-position types (`bert`, `gpt2`) are capped at it. |
| `num_hidden_layers` | int | `6` | |
| `num_attention_heads` | int | `6` | |
| `intermediate_size` | int | `1536` | |
| `max_position_embeddings` | int | `2048` | Context length. |
| `attn_implementation` | `sdpa` \| `eager` \| `flash_attention_2` | `sdpa` | SDPA uses PyTorch's fused attention (FlashAttention kernels on CUDA) and works on CPU; `flash_attention_2` needs the flash-attn package + CUDA. |
| `rope_theta` | float | `null` | Rotary base for RoPE architectures; `null` uses the architecture default. |
| `pooling` | `mean` \| `cls` \| `max` | `mean` | How per-position states become one vector for the head. |

#### `family: conv`

A 1D convolutional motif scanner: convolution plus pooling is position-invariant
by construction, the right bias for regulatory DNA, where elements are short
motifs at variable offsets. Supports `task.kind: supervised` only.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `family` | `conv` | — | Required. |
| `channels` | list[int] | `[19, 39, 54]` | Filters per layer. |
| `kernel_sizes` | list[int] | `[16, 17, 18]` | Filter width per layer; same length as `channels`. |
| `pool_width` | int | `16` | Width and stride of the max-pool after the stack. |
| `embed_dim` | int | `4` | Learned token embedding width. At 4 it can represent one-hot ACGT exactly. |
| `activation` | `relu` \| `gelu` | `relu` | |
| `pooling` | `flatten` \| `max` \| `mean` | `flatten` | `flatten` keeps the positional layout the filters produced — motif spacing is signal — and sizes the head from the sequence length, so **`tokenizer.max_length` becomes architecturally load-bearing** and every batch is padded to it. `max`/`mean` are length-agnostic. |

#### `family: graph`

A PyG attention network over SBOL composition graphs. Selected automatically
when `encoder.kind: graph`; takes its width from `model.hidden_size`.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `family` | `graph` | — | Defaulted from `encoder.kind`. |
| `num_hidden_layers` | int | `6` | |
| `num_attention_heads` | int | `6` | `hidden_size` must be divisible by this. |

`train.gradient_checkpointing` is a no-op for families without the HuggingFace
hook (`conv`, `graph`).

#### `family: titans`

TITANS uses the `causal` objective, the `sequence` encoder and the
`nonoverlap_kmer` tokenizer. Ordered streams are enabled automatically.
See [TITANS](titans.md) for the two blocks and their gradient horizons.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `family` | `titans` | — | Required. |
| `variant` | `mac` \| `gated_mac` | `mac` | Read incoming memory only, or also read and gate each post-update result. |
| `num_layers` | int | `4` | Number of MAC blocks. |
| `num_attention_heads` | int | `4` | Attention heads; must divide `model.hidden_size`. |
| `persistent_tokens` | int | `4` | Learned persistent tokens in each `[P; H; Z]` attention layout. |
| `segment_length` | int | `32` | Positive number of tokens per segment. |
| `memory_expansion_factor` | int | `4` | Hidden expansion of the functional residual-memory MLP. |
| `projection_kernel_size` | int | `4` | Causal depthwise Q/K/V projection kernel. |
| `alpha_initial` | float | `0.001` | Initial memory-decay gate. |
| `eta_initial` | float | `0.9` | Initial surprise-momentum gate. |
| `theta_initial` | float | `0.001` | Initial surprise-gradient step gate. |
| `tie_embeddings` | bool | `true` | Tie token embeddings to the causal LM head. |

## `task`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `kind` | `supervised` \| `frozen` \| `mlm` \| `causal` | `frozen` | `frozen` trains a head over a frozen backbone; `supervised` fine-tunes end to end; `mlm` is masked-LM pretraining; `causal` is decoder next-token pretraining (a transformer decoder or TITANS). |
| `objective` | `regression` \| `classification` | `regression` | Supervised head + loss. |
| `num_classes` | int | `null` | **Required** for `classification`. |
| `target_transform` | `none` \| `log1p` | `none` | `log1p` trains regression in log space and reports metrics in the original space. |
| `mlm_probability` | float | `0.15` | Fraction of content tokens masked (`mlm` only). |

See [capabilities.md](capabilities.md) for how modality and objective combine.

## `packing`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `enabled` | bool | `false` | Concatenate tokenized documents into fixed-length blocks with no padding, so every position carries signal. The training unit becomes a block, not a document. For `task.kind: mlm` or `causal`, used with `streaming`. |
| `block_size` | int | `512` | Tokens per packed block. Must be ≤ `model.arch.max_position_embeddings`. |

## `stream`

This section is for recurrent/fast-weight model state, while top-level
`streaming` is only an input-loading strategy. It currently applies to TITANS.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `enabled` | bool | `false` | Defaults to `true` for TITANS, which requires ordered windows. |
| `gradient_horizon` | int | `3` | Number of consecutive segments linked by autograd before state is detached. |
| `memory_mode` | `adaptive` \| `frozen` \| `none` | `adaptive` | Read/write memory, read-only memory, or zero retrieval/no update. |
| `shuffle_streams` | bool | `true` | Seeded shuffle of whole stream assignment; never shuffles tokens within a stream. |

## `splits`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `strategy` | `random` \| `stratified` \| `hash` | `random` | `stratified` balances label bins across partitions (requires labels); `hash` assigns each record by hashing its IRI — stable as the corpus grows and required for `streaming`. |
| `ratios` | [float, float, float] | `[0.8, 0.1, 0.1]` | train/val/test; must sum to 1.0. |

The `random`/`stratified` index splits are pure functions of `(n, ratios, seed,
strategy)`; the `hash` split is a pure function of `(iri, ratios, seed)` per
record — both reproducible across runs.

## `train`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `batch_size` | int | `16` | |
| `epochs` | int | `10` | |
| `lr` | float | `2e-5` | AdamW learning rate. |
| `weight_decay` | float | `0.01` | |
| `grad_accum` | int | `1` | Gradient accumulation steps. |
| `max_grad_norm` | float | `1.0` | Gradient clipping. |
| `amp` | bool | `true` | Mixed precision (active on CUDA). |
| `precision` | `fp16` \| `bf16` \| `fp32` | `fp16` | Autocast dtype when `amp` is on and the device is CUDA. `bf16` needs no loss scaler and is the stable choice at scale; `fp32` disables autocast even with `amp` on. |
| `num_workers` | int | `0` | DataLoader workers. |
| `max_steps` | int | `null` | Step budget. When set, optimizer steps (not `epochs`) end the run, and evaluation/checkpointing can follow a step cadence — the mode for pretraining over a large corpus. |
| `eval_every_n_steps` | int | `null` | Validate every N optimizer steps instead of at epoch boundaries. |
| `checkpoint_every_n_steps` | int | `null` | Write a rolling, resumable `last.pt` every N steps. |
| `gradient_checkpointing` | bool | `false` | Trade compute for memory in the transformer (HuggingFace backbones/LMs). |
| `compile` | bool | `false` | Wrap the model in `torch.compile`. |
| `distributed` | object | defaults | Multi-GPU / multi-node strategy (single-process by default). |
| `early_stop` | object | `null` | Omit to disable. |

Checkpoints (`best.pt`, `last.pt`) carry full optimizer/scheduler/scaler/RNG
state. TITANS checkpoints additionally carry the ordered-dataset cursor and
active neural-memory states, so they resume at the next unseen window. Resume a
run with `synbiotorch train <config> --resume <output_dir>/last.pt`.

### `train.distributed`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `strategy` | `none` \| `ddp` | `none` | `ddp` replicates the model and all-reduces gradients across ranks (works on CPU/gloo). It does not shard parameters, so it gives no memory saving. |
| `find_unused_parameters` | bool | `false` | DDP only; enable when some parameters get no gradient (e.g. an unused pooler). |

Launch a distributed run with `torchrun`, which sets the rank/world environment:

```bash
torchrun --nproc_per_node=<gpus> -m synbiotorch.cli train <config>   # set train.distributed.strategy: ddp
```

Each rank reads a disjoint slice of the data (a `DistributedSampler` for in-memory
corpora; rank×worker shard assignment for `streaming`). Only rank 0 writes
checkpoints, `metrics.jsonl`, and W&B; validation metrics are averaged across
ranks so metric-driven decisions stay consistent.

`ddp` is for data-parallel scaling, not for fitting a model larger than one
device. Sharded training (FSDP/ZeRO), which shards parameters/grads/optimizer
state across GPUs, is a planned addition that needs validation on real GPU
hardware and is not part of this layer yet.

### `train.early_stop`

| Field | Type | Default |
|-------|------|---------|
| `monitor` | str | `val_loss` |
| `patience` | int | `5` |
| `mode` | `min` \| `max` | `min` |
| `min_delta` | float | `0.0` |

Monitor names are `train_loss`, `val_loss`, and the task's validation metrics
(`val_mae` / `val_mse` / `val_r2`, `val_accuracy`, or `val_masked_accuracy`).

## `wandb`

Tracking is off unless `enabled: true`. When on, the `WandbLogger` callback logs
per-step `train/step_loss` and `train/lr`, per-epoch `train/*` and `val/*`
metrics, the resolved `RunConfig` as the run config, and the corpus fingerprint,
object count, split sizes, and seed as run-summary lineage. The API key is read
from the `WANDB_API_KEY` environment variable and is never a config field.

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `enabled` | bool | `false` | Turn tracking on. |
| `project` | str | `null` | W&B project. |
| `entity` | str | `null` | W&B entity (team/user). |
| `mode` | `online` \| `offline` \| `disabled` | `online` | `offline` logs locally for later sync; `disabled` is a no-op backend. |
| `run_name` | str | `null` | Run display name. |
| `tags` | list[str] | `[]` | Run tags. |
| `group` | str | `null` | Run group. |
| `job_type` | str | `null` | Run job type. |
| `watch_model` | bool | `false` | Log gradient/parameter histograms via `wandb.watch` (heavy on large backbones). |
| `log_freq` | int | `100` | Steps between per-step metric flushes and gradient logs. |
| `log_model` | bool | `true` | Push `best.pt` + `config.resolved.yaml` as a `model` Artifact (aliased `best` and the corpus fingerprint) at train end. |

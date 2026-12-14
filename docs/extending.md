# Extending synbio-torch

synbio-torch is a set of `Protocol`s with interchangeable implementations. Adding a
capability means writing one implementation and registering it in the relevant
`build_*` factory; the training engine and pipeline stay untouched.

## Add a tokenizer

Implement the `Tokenizer` protocol (`synbiotorch.tokenize.base`):

```python
class MyTokenizer:
    @property
    def vocab_size(self) -> int: ...
    @property
    def pad_token_id(self) -> int: ...
    @property
    def mask_token_id(self) -> int | None: ...
    @property
    def special_token_ids(self) -> frozenset[int]: ...
    @property
    def max_length(self) -> int: ...
    def tokenize_content(self, sequence: str) -> list[int]: ...   # no special wrapping
    def encode(self, sequence: str) -> Encoded: ...               # with <cls>/<sep>
```

Register it in `build_tokenizer` and add a `kind` to `TokenizerConfig`.

## Add an encoder (input modality)

A tensor encoder implements `Encoder` (`synbiotorch.encoders.base`):

```python
class MyEncoder:
    def encode(self, obj: Design) -> ModelInput: ...   # input_ids, attention_mask, label
    @property
    def output_spec(self) -> EncoderSpec: ...              # vocab_size, pad/mask ids, max_length
```

Register it in `build_encoder` and add a `kind` to `EncoderConfig`. Encoders that
produce a non-tensor batch (like the graph encoder, which returns a PyG `Data`)
are wired in the pipeline alongside a matching `BatchAdapter` and loader.

## Add an objective (task)

Implement the `Task` protocol (`synbiotorch.tasks.base`):

```python
class MyTask:
    label_dtype: str  # "float" or "long"
    def loss(self, logits, labels): ...
    def predict(self, logits): ...
    def epoch_metrics(self, preds, labels) -> dict[str, float]: ...
    @property
    def primary_metric(self) -> tuple[str, str]: ...   # (name, "min"|"max")
```

Register it in `build_task` and add a `kind` to `TaskConfig`. If the objective
needs a different head/model, extend `build_model` (as `mlm` and `causal` do, each
wrapping a different HuggingFace `AutoModelFor…`). A new objective may also need a
matching collator — `supervised` pads, `mlm` masks, `causal` shifts targets.

## Add a model architecture

Architectures are a family under `model.arch`, discriminated by `family`.
For a pooled sequence model, subclass `SequenceBackbone` (`synbiotorch.models.conv`).

```python
class MyBackbone(SequenceBackbone):
    def forward(self, input_ids, attention_mask) -> tuple[Tensor, Tensor]:
        ...  # features [B, L', C] channels-last, plus the mask for L'
    @property
    def out_channels(self) -> int: ...
    def out_length(self, in_length: int) -> int: ...   # pure arithmetic
```

Returning the mask alongside the features is what makes the contract general:
an architecture that changes sequence length (a convolution or pooling stack)
must hand downstream pooling the mask for its *own* output, not the input's.
`out_length` is arithmetic over the config so a head can be sized before any
tensor exists.

It is a base class rather than a `Protocol` deliberately — a HuggingFace module
also has a `forward(input_ids, attention_mask)`, so a structural check could not
tell the two apart, and `SequenceModel` needs that distinction to know how to
read the output.

Define a Pydantic architecture with a `family` literal and `extra="forbid"`.
For a family with its own package, keep the schema alongside the model, as in
`synbiotorch.models.titans.config`. The schema must load before `RunConfig`
and the model builders. Add the schema to `ArchUnion` in `synbiotorch.config.model`
and register the backbone in `synbiotorch.models.factory.build_architecture`.

Choose a `pooling` default in the architecture schema. The interchangeable
poolers in `synbiotorch.models.pooling` have no trainable parameters, and
their `output_dim` determines the input width of the head. A
pooler whose width depends on sequence length (like `flatten`) must also be
reported by `requires_fixed_length`, so batches are padded to a constant length
rather than to their own longest member.

Nothing in the pipeline, trainer, tasks, or heads changes.

Architecture is independent of **modality**: `encoder.kind` decides the batch
shape, `model.arch.family` decides what consumes it. The `graph` family is a
family in the same union, but it takes a PyG `Data` rather than token ids, so it
is built by `build_graph_model` and paired with `GraphBatchAdapter`.

For a stateful causal model, follow the TITANS dispatch in `build_model`. The
model supplies `initial_state`, `forward_segment` and `state_from_dict`.
Each call returns logits and one replacement state per row.
`StatefulCausalBatchAdapter` processes only active rows, and `StreamStateStore`
owns stream identity, detachment and removal. Pass `state_from_dict=model.state_from_dict`
when constructing an adapter that will restore checkpoints. The training
pipeline does this automatically and uses a separate adapter for validation.

## Add a callback

Subclass `Callback` (`synbiotorch.engine.callbacks`) and override
`on_train_start` / `on_step_end` / `on_epoch_end` / `on_train_end`. The bundled
callbacks are `EarlyStopping`, `ModelCheckpoint`, `PeriodicCheckpoint`,
`MetricLogger`, and `WandbLogger`; the pipeline assembles them from config.
`on_train_end` is guaranteed to run (the trainer tears callbacks down in a
`finally`), so it is the place to release resources. `on_step_end(trainer, step,
logs)` fires after each optimizer step with `step_loss` and `lr`. Callbacks that
write should gate on rank (the bundled ones take `is_main`) so a distributed run
writes once.

## Add a batch modality

To train on a batch shape the engine doesn't yet understand, implement a
`BatchAdapter` (`synbiotorch.engine.batch`):

```python
class MyBatchAdapter:
    def to_device(self, batch, device): ...
    def forward(self, model, batch) -> torch.Tensor: ...   # logits
    def labels(self, batch) -> torch.Tensor: ...
```

Pass it to `Trainer(..., batch_adapter=...)`. `TensorBatchAdapter` handles
`dict[str, Tensor]` batches; `GraphBatchAdapter` handles PyG `Batch` objects.

## Add a data source

Implement the `Corpus` protocol (`synbiotorch.data.corpus`) — `__iter__` yielding
`Design`s and a `fingerprint()` for caching — in a module under
`synbiotorch.sources`, then register it in `build_corpus` with a new
`CorpusConfig.source`. The existing sources (`fasta`, `table`, `genbank`, `sbol`,
`sbol_db`, `synthetic`) are the templates. Downstream code (materialization,
splitting, encoding, training) works unchanged.

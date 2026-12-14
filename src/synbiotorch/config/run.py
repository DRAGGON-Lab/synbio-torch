"""Run configuration, cross-component validation and YAML serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from synbiotorch.config.data import CorpusConfig, EncoderConfig, PackingConfig, SplitConfig, TokenizerConfig
from synbiotorch.config.model import ModelConfig, _tag_arch
from synbiotorch.config.training import StreamConfig, TaskConfig, TrainConfig, WandbConfig
from synbiotorch.exceptions import ConfigError


class RunConfig(BaseModel):
    seed: int = 42
    output_dir: str = "runs/default"
    # Stream the corpus from sharded Parquet instead of loading it all into RAM.
    # Requires a hash split and a step budget (``train.max_steps``). Sequence and
    # MLM modalities only; the graph path stays in-memory.
    streaming: bool = False
    corpus: CorpusConfig
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    packing: PackingConfig = Field(default_factory=PackingConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    splits: SplitConfig = Field(default_factory=SplitConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    @model_validator(mode="before")
    @classmethod
    def _default_graph_arch_family(cls, data: Any) -> Any:
        """Tag an untagged ``arch`` as ``graph`` when the encoder is the graph modality.

        Runs before ``ModelConfig`` validation, which would otherwise default it
        to ``transformer``. Graph configs predating the union carry an ``arch``
        with only ``num_hidden_layers``/``num_attention_heads``, and tagging them
        transformer would both misdescribe them in the resolved config and trip
        the encoder/family check below.
        """
        if not isinstance(data, dict):
            return data
        encoder = data.get("encoder")
        kind = encoder.get("kind") if isinstance(encoder, dict) else getattr(encoder, "kind", None)
        if kind != "graph":
            return data
        model = data.get("model")
        if model is None:
            # No model block at all: the graph modality has only one architecture.
            return {**data, "model": {"arch": {"family": "graph"}}}
        if not isinstance(model, dict):
            # An already-constructed ModelConfig states its family; honor it and
            # let the consistency check below report any disagreement.
            return data
        if "arch" not in model:
            return {**data, "model": {**model, "arch": {"family": "graph"}}}
        tagged = _tag_arch(model, "graph")
        return data if tagged is model else {**data, "model": tagged}

    @model_validator(mode="after")
    def _check_model_task(self) -> "RunConfig":
        """Reject architecture/modality/objective combinations that cannot be built."""
        family = self.model.arch.family
        if (self.encoder.kind == "graph") != (family == "graph"):
            raise ConfigError(
                f"encoder.kind '{self.encoder.kind}' and model.arch.family '{family}' disagree; "
                "the graph modality requires the graph family and vice versa"
            )
        if family == "conv":
            if self.task.kind != "supervised":
                raise ConfigError(
                    f"task.kind '{self.task.kind}' requires a transformer architecture; "
                    "the conv family supports 'supervised' only"
                )
            if self.packing.enabled:
                raise ConfigError("packing.enabled requires a transformer architecture")
        return self

    @model_validator(mode="after")
    def _check_cross_layer_contracts(self) -> "RunConfig":
        if self.model.arch.family != "titans":
            if self.stream.enabled:
                raise ConfigError("stream.enabled currently requires model.arch.family: titans")
            return self
        if self.task.kind != "causal":
            raise ConfigError("model.arch.family: titans requires task.kind: causal")
        if self.tokenizer.kind != "nonoverlap_kmer":
            raise ConfigError("model.arch.family: titans currently requires tokenizer.kind: nonoverlap_kmer")
        if self.encoder.kind != "sequence":
            raise ConfigError("TITANS requires encoder.kind: sequence")
        if not self.stream.enabled:
            if "enabled" in self.stream.model_fields_set:
                raise ConfigError("TITANS requires stream.enabled: true")
            self.stream = self.stream.model_copy(update={"enabled": True})
        if self.streaming or self.packing.enabled:
            raise ConfigError("TITANS ordered streams do not use generic streaming or token packing")
        if self.train.max_steps is None or self.train.max_steps <= 0:
            raise ConfigError("TITANS ordered-stream training requires a positive train.max_steps")
        if self.train.num_workers != 0:
            raise ConfigError("TITANS stateful cursor checkpointing currently requires train.num_workers: 0")
        if self.train.distributed.strategy != "none":
            raise ConfigError("distributed TITANS stateful forward and per-rank checkpointing are not implemented")
        if self.train.amp or self.train.precision != "fp32":
            raise ConfigError("adaptive TITANS AMP is not yet qualified; use train.amp: false and precision: fp32")
        if self.train.compile or self.train.gradient_checkpointing:
            raise ConfigError("adaptive TITANS compile and gradient checkpointing are not yet supported")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        text = Path(path).read_text()
        raw = yaml.safe_load(text) or {}
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

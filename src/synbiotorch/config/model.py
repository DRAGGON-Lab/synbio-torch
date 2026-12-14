"""Model settings and the discriminated union of supported architectures."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from synbiotorch.exceptions import ConfigError
from synbiotorch.models.titans.config import TitansArch


class ArchConfig(BaseModel):
    """The ``transformer`` architecture family — a HuggingFace encoder or decoder.

    ``model_type`` selects any HuggingFace architecture: ``bert``/``modernbert``
    for MLM, ``gpt2``/``gpt_neox``/``llama`` for causal. RoPE-based types
    (``modernbert``, ``gpt_neox``, ``llama``) extrapolate past
    ``max_position_embeddings`` instead of failing, which is what makes long
    context practical; ``rope_theta`` tunes their rotary base.

    ``family`` tags this member of the ``model.arch`` union. Configs written
    before the union existed omit it and are defaulted to ``transformer``.
    """

    # extra="forbid" so a mis-tagged arch block fails loudly instead of silently
    # dropping the fields that belong to another family.
    model_config = ConfigDict(extra="forbid")

    family: Literal["transformer"] = "transformer"
    model_type: str = "bert"
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    intermediate_size: int = 1536
    max_position_embeddings: int = 2048
    # PyTorch SDPA dispatches to FlashAttention kernels on CUDA and works on CPU;
    # ``flash_attention_2`` needs the flash-attn package + CUDA.
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "sdpa"
    # Rotary base for RoPE architectures; None uses the architecture's default.
    rope_theta: float | None = None
    # How per-position hidden states are reduced to one vector for the head.
    # ``flatten`` is deliberately absent: on a transformer it would force
    # fixed-length padding on every run and produce a hidden_size x length head.
    pooling: Literal["mean", "cls", "max"] = "mean"


class ConvArch(BaseModel):
    """The ``conv`` architecture family — a 1D convolutional motif scanner.

    Convolution plus max-pooling is a position-invariant motif detector, which
    is the right inductive bias for regulatory DNA: promoter elements are short
    motifs at variable offsets. ``channels`` and ``kernel_sizes`` are
    per-layer and must be the same length.

    There are no pretrained convolutional checkpoints to load, so
    ``model.from_scratch`` does not apply and may be omitted.
    """

    model_config = ConfigDict(extra="forbid")

    family: Literal["conv"]
    channels: tuple[int, ...] = (19, 39, 54)
    kernel_sizes: tuple[int, ...] = (16, 17, 18)
    # Width and stride of the max-pool applied after the convolution stack.
    pool_width: int = 16
    # Width of the learned token embedding feeding the first convolution. The
    # default of 4 mirrors one-hot ACGT, which it can represent exactly.
    embed_dim: int = 4
    activation: Literal["relu", "gelu"] = "relu"
    # ``flatten`` keeps positional information, which motif spacing depends on,
    # and requires fixed-length padding. ``max``/``mean`` are length-agnostic.
    pooling: Literal["flatten", "max", "mean"] = "flatten"

    @model_validator(mode="after")
    def _check_stack(self) -> "ConvArch":
        if not self.channels or len(self.channels) != len(self.kernel_sizes):
            raise ConfigError(
                f"arch.channels and arch.kernel_sizes must be non-empty and the same length; "
                f"got {len(self.channels)} and {len(self.kernel_sizes)}"
            )
        if min(self.channels) < 1 or min(self.kernel_sizes) < 1 or self.pool_width < 1 or self.embed_dim < 1:
            raise ConfigError("arch.channels, kernel_sizes, pool_width and embed_dim must all be positive")
        return self


class GraphArch(BaseModel):
    """The ``graph`` architecture family — a PyG attention network over composition graphs.

    Reuses ``num_hidden_layers``/``num_attention_heads``, and takes its width
    from ``model.hidden_size``. Selected automatically when ``encoder.kind`` is
    ``graph``, since that modality has no other architecture.
    """

    model_config = ConfigDict(extra="forbid")

    family: Literal["graph"]
    num_hidden_layers: int = 6
    num_attention_heads: int = 6


# Discriminated on ``family``. Configs predating the union omit the tag and are
# defaulted by the validators on ModelConfig (transformer) and RunConfig (graph,
# when the encoder says so).
ArchUnion = Annotated[ArchConfig | ConvArch | GraphArch | TitansArch, Field(discriminator="family")]


def _tag_arch(data: Any, family: str) -> Any:
    """Return ``data`` with ``model.arch.family`` defaulted, without mutating the input."""
    if not isinstance(data, dict):
        return data
    arch = data.get("arch")
    if not isinstance(arch, dict) or "family" in arch:
        return data
    return {**data, "arch": {"family": family, **arch}}


class ModelConfig(BaseModel):
    # A HuggingFace hub id, or a local path to a checkpoint saved by a prior run
    # (e.g. the backbone written out by an MLM pretraining run).
    backbone: str = "zhihan1996/DNABERT-2-117M"
    hidden_size: int = 768
    dropout: float = 0.1
    # When true, build the encoder from ``arch`` + the tokenizer vocab instead of
    # downloading pretrained weights — the from-scratch MLM pretraining path.
    # Transformer-only: the other families have no pretrained weights to load,
    # so they are always built from ``arch`` and may omit this.
    from_scratch: bool = False
    arch: ArchUnion = Field(default_factory=ArchConfig)

    @model_validator(mode="before")
    @classmethod
    def _default_arch_family(cls, data: Any) -> Any:
        """Normalize legacy TITANS settings and tag untagged transformer architectures."""
        if not isinstance(data, dict) or not ({"kind", "titans"} & data.keys()):
            return _tag_arch(data, "transformer")

        # The old resolved YAML included both architectures with unused defaults.
        data = data.copy()
        kind = data.pop("kind", None)
        legacy = data.pop("titans", {})
        if kind == "titans":
            if "arch" in data and data["arch"] not in (ArchConfig(), ArchConfig().model_dump()):
                raise ConfigError("use only model.arch.family: titans, without model.kind or model.titans")
            data["arch"] = TitansArch.model_validate(legacy)
            if data.get("from_scratch") is False:
                del data["from_scratch"]
            return data
        if kind != "transformers" or TitansArch.model_validate(legacy) != TitansArch():
            raise ConfigError("move TITANS settings to model.arch and set family: titans")
        arch = data.get("arch")
        if isinstance(arch, TitansArch) or (isinstance(arch, dict) and arch.get("family") == "titans"):
            raise ConfigError("model.kind: transformers conflicts with model.arch.family: titans")
        return _tag_arch(data, "transformer")

    def _differs_from_default(self, name: str) -> bool:
        """Whether ``name`` was set to something other than its default.

        A field merely *present* is not enough: ``config.resolved.yaml`` is
        dumped with every field, so a round-trip would otherwise trip the
        checks below on values the run never used.
        """
        return name in self.model_fields_set and getattr(self, name) != type(self).model_fields[name].default

    @model_validator(mode="after")
    def _check_family_fields(self) -> "ModelConfig":
        """Normalize, then reject, fields that cannot apply to the chosen family.

        ``from_scratch`` is normalized rather than merely validated so the
        resolved config records what was actually built and reloads cleanly.
        """
        if self.arch.family == "transformer":
            return self
        family = self.arch.family
        if "from_scratch" in self.model_fields_set and not self.from_scratch:
            raise ConfigError(
                f"model.from_scratch: false is not valid for the '{family}' architecture family; "
                "there are no pretrained weights to load, so it is always built from model.arch"
            )
        self.from_scratch = True
        if self._differs_from_default("backbone"):
            raise ConfigError(f"model.backbone applies only to the transformer family, not '{family}'")
        if family == "conv" and self._differs_from_default("hidden_size"):
            raise ConfigError("model.hidden_size does not apply to the conv family; width comes from arch.channels")
        if isinstance(self.arch, TitansArch):
            if self.hidden_size <= 0 or self.hidden_size % self.arch.num_attention_heads:
                raise ConfigError("model.hidden_size must be positive and divisible by TITANS attention heads")
            if self._differs_from_default("dropout"):
                raise ConfigError("model.dropout does not apply to TITANS")
        return self

    @model_serializer(mode="wrap")
    def _resolved_model(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Omit unused transformer defaults from resolved TITANS configs.
        fields = handler(self)
        if isinstance(self.arch, TitansArch):
            fields.pop("backbone", None)
            fields.pop("dropout", None)
        return fields

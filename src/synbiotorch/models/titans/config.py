"""TITANS block variants and architecture parameters."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from synbiotorch.exceptions import ConfigError

Variant = Literal["mac", "gated_mac"]


class TitansArch(BaseModel):
    """Stateful causal model with segment-level or gated per-token memory reads."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["titans"] = "titans"
    variant: Variant = "mac"
    num_layers: int = 4
    num_attention_heads: int = 4
    persistent_tokens: int = 4
    segment_length: int = 32
    memory_expansion_factor: int = 4
    projection_kernel_size: int = 4
    alpha_initial: float = 0.001
    eta_initial: float = 0.9
    theta_initial: float = 0.001
    tie_embeddings: bool = True

    @model_validator(mode="after")
    def _check_titans(self) -> "TitansArch":
        if self.num_layers <= 0 or self.num_attention_heads <= 0 or self.persistent_tokens <= 0:
            raise ConfigError("TITANS layers, heads, and persistent tokens must be positive")
        if self.segment_length <= 0:
            raise ConfigError("TITANS segment_length must be positive")
        if self.memory_expansion_factor <= 0:
            raise ConfigError("TITANS memory expansion must be positive")
        if self.projection_kernel_size < 2:
            raise ConfigError("TITANS projection kernel must be at least two")
        if not 0.0 < self.alpha_initial < 1.0:
            raise ConfigError("TITANS alpha_initial must be in (0, 1)")
        if not 0.0 < self.eta_initial < 1.0:
            raise ConfigError("TITANS eta_initial must be in (0, 1)")
        if not 0.0 < self.theta_initial < 1.0:
            raise ConfigError("TITANS theta_initial must be in (0, 1)")
        return self


# Retain the class name used in existing Pydantic schemas.
Arch = TitansArch

"""Objectives, optimization, ordered streams, distributed execution and tracking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from synbiotorch.exceptions import ConfigError


class TaskConfig(BaseModel):
    kind: Literal["supervised", "mlm", "frozen", "causal"] = "frozen"
    objective: Literal["regression", "classification"] = "regression"
    num_classes: int | None = None
    target_transform: Literal["none", "log1p", "standardize"] = "none"
    # Train-partition statistics for ``target_transform: standardize``. They are
    # stated in the config rather than derived at runtime so the transform is
    # part of the run's declared specification and cannot drift with the split.
    target_mean: float | None = None
    target_std: float | None = None
    mlm_probability: float = 0.15

    @model_validator(mode="after")
    def _check_classes(self) -> "TaskConfig":
        if self.objective == "classification" and not self.num_classes:
            raise ConfigError("task.num_classes is required for classification")
        return self

    @model_validator(mode="after")
    def _check_target_transform(self) -> "TaskConfig":
        if self.target_transform == "standardize":
            if self.target_mean is None or self.target_std is None:
                raise ConfigError("task.target_mean and task.target_std are required for target_transform: standardize")
            if self.target_std <= 0:
                raise ConfigError("task.target_std must be positive")
        return self


class EarlyStopConfig(BaseModel):
    monitor: str = "val_loss"
    patience: int = 5
    mode: Literal["min", "max"] = "min"
    min_delta: float = 0.0


class WandbConfig(BaseModel):
    """Weights & Biases experiment tracking. Disabled by default.

    The API key is read from the ``WANDB_API_KEY`` environment variable and is
    never a config field. The resolved ``RunConfig`` is logged as the W&B run
    config, so the dashboard inherits the same reproducibility anchor as the
    serialized ``config.resolved.yaml``.
    """

    enabled: bool = False
    project: str | None = None
    entity: str | None = None
    mode: Literal["online", "offline", "disabled"] = "online"
    run_name: str | None = None
    tags: tuple[str, ...] = ()
    group: str | None = None
    job_type: str | None = None
    # Log gradient/parameter histograms via wandb.watch. Heavy on large
    # backbones, so opt-in.
    watch_model: bool = False
    # Steps between per-step metric flushes and gradient logs.
    log_freq: int = 100
    # Push the best checkpoint as a model Artifact at train end.
    log_model: bool = True


class DistributedConfig(BaseModel):
    """Multi-GPU / multi-node strategy. ``none`` is plain single-process.

    ``ddp`` replicates the model and all-reduces gradients across ranks (works on
    CPU/gloo, so the orchestration is testable without GPUs). It does not shard
    parameters, so it gives no memory saving — training a model larger than one
    device (e.g. via FSDP) is a future addition that needs GPU validation.
    """

    strategy: Literal["none", "ddp"] = "none"
    find_unused_parameters: bool = False


MemoryMode = Literal["adaptive", "frozen", "none"]


class StreamConfig(BaseModel):
    """Ordered stateful sequence execution for recurrent or fast-weight models."""

    enabled: bool = False
    gradient_horizon: int = 3
    memory_mode: MemoryMode = "adaptive"
    shuffle_streams: bool = True

    @model_validator(mode="after")
    def _check_stream(self) -> "StreamConfig":
        if self.gradient_horizon <= 0:
            raise ConfigError("stream.gradient_horizon must be positive")
        return self


class TrainConfig(BaseModel):
    batch_size: int = 16
    epochs: int = 10
    lr: float = 2e-5
    weight_decay: float = 0.01
    grad_accum: int = 1
    max_grad_norm: float = 1.0
    amp: bool = True
    # Autocast precision when ``amp`` is on and the device is CUDA. ``bf16`` needs
    # no loss scaler and is the stable choice for large models; ``fp32`` disables
    # autocast even when ``amp`` is on.
    precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    num_workers: int = 0
    # Step-budgeted training. When ``max_steps`` is set it, not ``epochs``, ends
    # the run, and evaluation/checkpointing can run on a step cadence rather than
    # at epoch boundaries — the right mode for pretraining over a large corpus.
    max_steps: int | None = None
    eval_every_n_steps: int | None = None
    checkpoint_every_n_steps: int | None = None
    gradient_checkpointing: bool = False
    compile: bool = False
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    early_stop: EarlyStopConfig | None = None

"""Typed settings for a single training run.

Use the short names with the module, for example ``config.Model(arch=...)``.
The original constructor names remain available for direct imports.
"""

from synbiotorch.config.data import CorpusConfig, EncoderConfig, PackingConfig, SplitConfig, TokenizerConfig
from synbiotorch.config.model import ArchConfig, ArchUnion, ConvArch, GraphArch, ModelConfig
from synbiotorch.config.run import RunConfig
from synbiotorch.config.training import (
    DistributedConfig,
    EarlyStopConfig,
    MemoryMode,
    StreamConfig,
    TaskConfig,
    TrainConfig,
    WandbConfig,
)
from synbiotorch.exceptions import ConfigError
from synbiotorch.models.titans.config import TitansArch
from synbiotorch.models.titans.config import Variant as TitansVariant

Corpus = CorpusConfig
Tokenizer = TokenizerConfig
Encoder = EncoderConfig
Split = SplitConfig
Packing = PackingConfig
Model = ModelConfig
Task = TaskConfig
Stream = StreamConfig
Train = TrainConfig
Distributed = DistributedConfig
EarlyStop = EarlyStopConfig
Wandb = WandbConfig

# Compatibility for the original standalone MAC constructor.
TitansConfig = TitansArch

__all__ = [
    "RunConfig",
    "ConfigError",
    "Corpus",
    "Tokenizer",
    "Encoder",
    "Split",
    "Packing",
    "Model",
    "Task",
    "Stream",
    "MemoryMode",
    "Train",
    "Distributed",
    "EarlyStop",
    "Wandb",
    "ArchUnion",
    "ArchConfig",
    "ConvArch",
    "GraphArch",
    "TitansArch",
    "TitansVariant",
    "TitansConfig",
    "CorpusConfig",
    "TokenizerConfig",
    "EncoderConfig",
    "SplitConfig",
    "PackingConfig",
    "ModelConfig",
    "TaskConfig",
    "StreamConfig",
    "TrainConfig",
    "DistributedConfig",
    "EarlyStopConfig",
    "WandbConfig",
]

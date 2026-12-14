"""Model families and the builders for validated run configurations."""

from typing import TYPE_CHECKING, Any

from synbiotorch.models import titans
from synbiotorch.models.heads import ClassificationHead, RegressionHead, build_head
from synbiotorch.models.titans import TitansCausalLM

__all__ = [
    "titans",
    "build_model",
    "build_architecture",
    "requires_fixed_length",
    "SequenceModel",
    "SequenceBackbone",
    "ConvBackbone",
    "MaskedLMModel",
    "CausalLMModel",
    "TitansCausalLM",
    "RegressionHead",
    "ClassificationHead",
    "build_head",
    "load_backbone",
]


# The architecture union imports family schemas through this package. Builders
# need the completed union, so load them only when requested.
if TYPE_CHECKING:
    from synbiotorch.models.factory import (
        CausalLMModel,
        ConvBackbone,
        MaskedLMModel,
        SequenceBackbone,
        SequenceModel,
        build_architecture,
        build_model,
        load_backbone,
        requires_fixed_length,
    )
else:

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(__all__))

    def __getattr__(name: str) -> Any:
        if name not in __all__:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        from synbiotorch.models import factory

        return getattr(factory, name)

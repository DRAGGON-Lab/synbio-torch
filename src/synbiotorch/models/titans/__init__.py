"""TITANS Memory-as-Context architectures."""

from synbiotorch.models.titans.causal import TitansCausalLM, TitansCausalOutput
from synbiotorch.models.titans.config import Arch, Variant
from synbiotorch.models.titans.mac import GatedMACBlock, MACBlock, MACOutput, mac_attention_mask
from synbiotorch.models.titans.memory import NeuralMemory, PaperResidualMemory
from synbiotorch.models.titans.state import NeuralMemoryState, TitansState

__all__ = [
    "Arch",
    "Variant",
    "TitansCausalLM",
    "TitansCausalOutput",
    "TitansState",
    "NeuralMemoryState",
    "NeuralMemory",
    "PaperResidualMemory",
    "MACBlock",
    "GatedMACBlock",
    "MACOutput",
    "mac_attention_mask",
]

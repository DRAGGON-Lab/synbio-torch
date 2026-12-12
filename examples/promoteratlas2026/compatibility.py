"""Validate the archived forward tuple without executing or constructing a predictor."""

import torch

from .provenance import Architecture


def validate_interface(
    spec: Architecture, inputs: torch.Tensor, outputs: tuple, *, return_latent: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return contiguous length-major logits and optional hidden states."""
    if inputs.ndim != 3 or inputs.shape[1] != spec.input_channels or not all(inputs.shape):
        raise ValueError("Expected nonempty [B,4,L] input")
    batch, _, length = inputs.shape
    if not isinstance(outputs, tuple) or len(outputs) != 2 + int(return_latent):
        raise ValueError("Unexpected return tuple")
    logits, attention, *hidden = outputs
    if not isinstance(attention, list) or len(attention) != spec.blocks:
        raise ValueError("Unexpected attention block count")

    def check(tensor: torch.Tensor, *shape: int) -> None:
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
            raise ValueError(f"Expected tensor shape {shape}")
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError("Expected finite CPU float32 tensors")

    check(inputs, batch, spec.input_channels, length)
    check(logits, batch, spec.output_channels, length)
    for scores in attention:
        check(scores, batch, spec.heads, length, length)
    if return_latent:
        check(hidden[0], batch, spec.width, length)
    return logits.transpose(1, 2).contiguous(), hidden[0].transpose(1, 2).contiguous() if hidden else None


def fixture(spec: Architecture) -> dict:
    values = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    scores = [torch.full((2, spec.heads, 3, 3), 1 / 3) for _ in range(spec.blocks)]
    latent = torch.zeros(2, spec.width, 3)
    logits, hidden = validate_interface(spec, values, (values, scores, latent), return_latent=True)
    assert hidden is not None
    return {"fixture_only": True, "logits": list(logits.shape), "latent": list(hidden.shape)}

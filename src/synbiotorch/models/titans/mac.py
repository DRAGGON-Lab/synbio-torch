"""Causal Memory-as-Context blocks with segment or per-token retrieval."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from synbiotorch.config.training import MemoryMode
from synbiotorch.models.titans.config import Arch
from synbiotorch.models.titans.memory import NeuralMemory
from synbiotorch.models.titans.state import NeuralMemoryState


def mac_attention_mask(persistent_tokens: int, segment_length: int, *, device: torch.device | None = None) -> Tensor:
    """Boolean ``[P; H; Z]`` mask where ``True`` blocks an attention edge."""

    layout_length = persistent_tokens + 2 * segment_length
    mask = torch.ones(layout_length, layout_length, dtype=torch.bool, device=device)
    mask[:persistent_tokens, :persistent_tokens] = False
    retrieval_start = persistent_tokens
    sequence_start = persistent_tokens + segment_length
    for position in range(segment_length):
        allowed = torch.cat(
            (
                torch.arange(persistent_tokens, device=device),
                torch.arange(retrieval_start, retrieval_start + position + 1, device=device),
                torch.arange(sequence_start, sequence_start + position + 1, device=device),
            )
        )
        mask[retrieval_start + position, allowed] = False
        mask[sequence_start + position, allowed] = False
    return mask


@dataclass(frozen=True)
class MACOutput:
    sequence: Tensor
    state: NeuralMemoryState
    retrieval: Tensor


class _MACBase(nn.Module):
    """Common persistent tokens, causal attention and neural memory."""

    silu_projection = False

    def __init__(
        self,
        d_model: int,
        *,
        num_heads: int,
        persistent_tokens: int,
        segment_length: int,
        memory_expansion_factor: int,
        projection_kernel_size: int,
        alpha_initial: float,
        eta_initial: float,
        theta_initial: float,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.segment_length = segment_length
        self.persistent_token_count = persistent_tokens
        self.memory = NeuralMemory(
            d_model,
            expansion_factor=memory_expansion_factor,
            projection_kernel_size=projection_kernel_size,
            alpha_initial=alpha_initial,
            eta_initial=eta_initial,
            theta_initial=theta_initial,
            silu_projection=self.silu_projection,
        )
        self.persistent_tokens = nn.Parameter(torch.empty(persistent_tokens, d_model))
        self.attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        nn.init.normal_(self.persistent_tokens, mean=0.0, std=0.02)
        self._init_layers()

    def _init_layers(self) -> None:
        raise NotImplementedError

    def initial_state(self) -> NeuralMemoryState:
        return self.memory.initial_state()

    def _attend(self, retrieval: Tensor, segment: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        expected = (self.segment_length, self.d_model)
        if retrieval.shape != expected or segment.shape != expected:
            raise ValueError(f"retrieval and segment must have shape {expected}")
        persistent = self.persistent_tokens.to(segment)
        layout = torch.cat((persistent, retrieval.to(segment), segment), dim=0).unsqueeze(0)
        packed = F.linear(layout, self.attention.in_proj_weight, self.attention.in_proj_bias)
        query, key, value = packed.chunk(3, dim=-1)
        batch, length, width = query.shape
        heads = self.attention.num_heads
        head_width = width // heads

        def split(values: Tensor) -> Tensor:
            return values.view(batch, length, heads, head_width).transpose(1, 2)

        query, key, value = map(split, (query, key, value))
        blocked = mac_attention_mask(
            self.persistent_token_count,
            self.segment_length,
            device=layout.device,
        )
        if valid_mask is not None:
            padding = F.pad(~valid_mask.repeat(2), (self.persistent_token_count, 0))
            blocked = blocked | padding
        additive = torch.zeros_like(blocked, dtype=layout.dtype).masked_fill(blocked, float("-inf"))
        scores = torch.matmul(query, key.transpose(-2, -1)) / (head_width**0.5)
        weights = torch.softmax(scores + additive.unsqueeze(0).unsqueeze(0), dim=-1)
        attended = torch.matmul(weights, value)
        merged = attended.transpose(1, 2).contiguous().view(batch, length, width)
        projected = F.linear(
            merged,
            self.attention.out_proj.weight,
            self.attention.out_proj.bias,
        )
        sequence_start = self.persistent_token_count + self.segment_length
        return projected[0, sequence_start:]


class MACBlock(_MACBase):
    """The original segment MAC. Writes affect subsequent segments."""

    def _init_layers(self) -> None:
        d_model = self.d_model
        self.output_norm = nn.LayerNorm(d_model)

    def integrate(self, retrieval: Tensor, segment: Tensor) -> Tensor:
        return self.output_norm(segment + self._attend(retrieval, segment))

    def forward(
        self,
        state: NeuralMemoryState,
        segment: Tensor,
        *,
        valid_mask: Tensor,
        memory_mode: MemoryMode,
        create_graph: bool,
    ) -> MACOutput:
        if memory_mode == "none":
            zeros = torch.zeros_like(segment)
            return MACOutput(self.integrate(zeros, segment), state, zeros)
        retrieval, query_history = self.memory.read_with_history(state, segment)
        sequence = self.integrate(retrieval, segment)
        next_state = (
            self.memory.update(
                state,
                sequence,
                valid_mask=valid_mask,
                query_history=query_history,
                create_graph=create_graph,
            )
            if memory_mode == "adaptive"
            else self.memory.freeze(state, sequence, query_history=query_history)
        )
        return MACOutput(sequence, next_state, retrieval)


class GatedMACBlock(_MACBase):
    """Composite MAC with causal post-write retrieval and a residual SwiGLU."""

    silu_projection = True

    def _init_layers(self) -> None:
        d_model = self.d_model
        self.input_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.position_embeddings = nn.Parameter(torch.empty(self.segment_length, d_model))
        nn.init.normal_(self.position_embeddings, mean=0.0, std=0.02)
        self.memory_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.output_gate = nn.Linear(2 * d_model, d_model)
        self.mlp_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.mlp_in = nn.Linear(d_model, 6 * d_model, bias=False)
        self.mlp_out = nn.Linear(3 * d_model, d_model, bias=False)

    def initial_state(self) -> NeuralMemoryState:
        state = super().initial_state()
        return replace(state, output_query_history=torch.zeros_like(state.query_history))

    def forward(
        self,
        state: NeuralMemoryState,
        segment: Tensor,
        *,
        valid_mask: Tensor,
        memory_mode: MemoryMode,
        create_graph: bool,
    ) -> MACOutput:
        valid = valid_mask.unsqueeze(-1)
        context = (self.input_norm(segment) + self.position_embeddings.to(segment)) * valid
        if memory_mode == "none":
            retrieval = torch.zeros_like(context)
            sequence = segment + self._attend(retrieval, context, valid_mask)
            next_state = state
        else:
            retrieval, history = self.memory.read_with_history(state, context)
            sequence = segment + self._attend(retrieval, context, valid_mask)
            next_state, post = self.memory.update_and_read(
                state,
                self.memory_norm(sequence) * valid,
                valid_mask=valid_mask,
                query_history=history,
                update_memory=memory_mode == "adaptive",
                create_graph=create_graph,
            )
            post = post.to(sequence)
            output_gate = self.output_gate(torch.cat((sequence, post), dim=-1)).sigmoid()
            sequence = sequence + output_gate * post
        gate, values = self.mlp_in(self.mlp_norm(sequence)).chunk(2, dim=-1)
        sequence = sequence + self.mlp_out(F.silu(gate) * values)
        return MACOutput(sequence, next_state, retrieval)


def build_mac_block(config: Arch, d_model: int) -> MACBlock | GatedMACBlock:
    block = MACBlock if config.variant == "mac" else GatedMACBlock
    return block(
        d_model,
        num_heads=config.num_attention_heads,
        persistent_tokens=config.persistent_tokens,
        segment_length=config.segment_length,
        memory_expansion_factor=config.memory_expansion_factor,
        projection_kernel_size=config.projection_kernel_size,
        alpha_initial=config.alpha_initial,
        eta_initial=config.eta_initial,
        theta_initial=config.theta_initial,
    )

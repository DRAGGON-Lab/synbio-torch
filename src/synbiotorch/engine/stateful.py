"""Batch adapter for ordered stateful causal-language-model windows."""

from __future__ import annotations

import math
from typing import Any, Mapping, Protocol, Sequence, cast, runtime_checkable

import torch
from torch import Tensor
from torch.nn import functional as F

from synbiotorch.config import MemoryMode
from synbiotorch.datasets.mlm_collator import IGNORE_INDEX
from synbiotorch.engine.stream_state import StateLoader, StreamState, StreamStateStore


class SegmentOutput(Protocol):
    @property
    def logits(self) -> Tensor: ...

    @property
    def states(self) -> Sequence[StreamState]: ...


@runtime_checkable
class StatefulCausalModel(Protocol):
    def initial_state(self) -> StreamState: ...

    def state_from_dict(self, payload: Mapping[str, object]) -> StreamState: ...

    def forward_segment(
        self, input_ids: Tensor, states: Sequence[Any], *, valid_mask: Tensor, memory_mode: MemoryMode
    ) -> SegmentOutput: ...


class StatefulCausalBatchAdapter:
    """Run ordered segments and detach carried state at the end of each window."""

    FORMAT_VERSION = 1
    label_key = "labels"

    def __init__(self, *, memory_mode: MemoryMode = "adaptive", state_from_dict: StateLoader | None = None) -> None:
        if memory_mode not in {"adaptive", "frozen", "none"}:
            raise ValueError(f"unknown memory mode: {memory_mode}")
        self.memory_mode = memory_mode
        self.store = StreamStateStore()
        self.state_from_dict = state_from_dict

    @property
    def stream_states(self) -> Mapping[str, StreamState]:
        return self.store.active

    def reset(self) -> None:
        self.store.active.clear()

    def to_device(
        self, batch: dict[str, Tensor | tuple[str, ...]], device: torch.device
    ) -> dict[str, Tensor | tuple[str, ...]]:
        return {name: value.to(device) if isinstance(value, Tensor) else value for name, value in batch.items()}

    def labels(self, batch: dict[str, Tensor | tuple[str, ...]]) -> Tensor:
        labels = batch[self.label_key]
        if not isinstance(labels, Tensor):
            raise TypeError("stateful causal labels must be a tensor")
        return labels

    def metric_contributions(
        self,
        logits: Tensor,
        labels: Tensor,
        batch: dict[str, Tensor | tuple[str, ...]],
    ) -> dict[str, tuple[Tensor, Tensor]]:
        """Return additive token-NLL and represented-base BPB components."""

        base_counts = batch.get("represented_base_counts")
        if not isinstance(base_counts, Tensor):
            raise TypeError("stateful causal metrics require represented_base_counts")
        if base_counts.shape != labels.shape:
            raise ValueError("represented_base_counts must match labels")
        active = labels.ne(IGNORE_INDEX)
        if bool(base_counts[active].le(0).any().item()):
            raise ValueError("every active label must have a positive represented-base count")
        per_token = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(labels)
        nll_sum = (per_token * active).sum()
        valid_tokens = active.sum()
        valid_bases = (base_counts * active).sum()
        return {
            "loss": (nll_sum, valid_tokens),
            "bits_per_base": (nll_sum / math.log(2.0), valid_bases),
        }

    def forward(
        self,
        model: torch.nn.Module,
        batch: dict[str, Tensor | tuple[str, ...]],
    ) -> Tensor:
        if not isinstance(model, StatefulCausalModel):
            raise TypeError("expected a causal model with explicit segment state")
        stream_ids = batch["stream_ids"]
        input_ids = batch["input_ids"]
        valid_mask = batch["valid_mask"]
        segment_counts = batch["segment_counts"]
        starts = batch["start_of_stream"]
        ends = batch["end_of_stream"]
        if not isinstance(stream_ids, Sequence) or isinstance(stream_ids, (str, bytes)):
            raise TypeError("stream_ids must be a sequence of strings")
        if not all(isinstance(value, str) for value in stream_ids):
            raise TypeError("stream_ids must be a sequence of strings")
        tensors = (input_ids, valid_mask, segment_counts, starts, ends)
        if not all(isinstance(value, Tensor) for value in tensors):
            raise TypeError("stateful causal batch fields must be tensors")
        input_ids = cast(Tensor, input_ids)
        valid_mask = cast(Tensor, valid_mask)
        segment_counts = cast(Tensor, segment_counts)
        starts = cast(Tensor, starts)
        ends = cast(Tensor, ends)
        batch_size, horizon, segment_length = input_ids.shape
        if batch_size != len(stream_ids):
            raise ValueError("stream identity count does not match batch rows")

        if valid_mask.shape != input_ids.shape or any(
            value.shape != (batch_size,) for value in (segment_counts, starts, ends)
        ):
            raise ValueError("invalid window mask or stream metadata shape")
        counts = segment_counts.tolist()
        if any(not 1 <= count <= horizon for count in counts):
            raise ValueError("segment count must be within the gradient horizon")

        states = self.store.acquire(stream_ids, starts.tolist(), model.initial_state, input_ids.device)
        rows: list[list[Tensor]] = [[] for _ in stream_ids]
        for step in range(max(counts)):
            active = [i for i, count in enumerate(counts) if step < count]
            output = model.forward_segment(
                input_ids[active, step],
                [states[i] for i in active],
                valid_mask=valid_mask[active, step],
                memory_mode=self.memory_mode,
            )
            if output.logits.shape[:2] != (len(active), segment_length):
                raise ValueError("segment logits must align with the active rows and positions")
            for row, logits, state in zip(active, output.logits, output.states, strict=True):
                rows[row].append(logits)
                states[row] = state
        # Completed rows receive only ignored labels in the remaining segments.
        result = torch.stack([F.pad(torch.stack(row), (0, 0, 0, 0, 0, horizon - len(row))) for row in rows])
        self.store.commit(stream_ids, ends.tolist(), states)
        return result

    def state_dict(self) -> dict[str, object]:
        return {
            "format_version": self.FORMAT_VERSION,
            "memory_mode": self.memory_mode,
            "stream_states": self.store.state_dict(),
        }

    def load_state_dict(self, payload: Mapping[str, object]) -> None:
        if payload.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("unsupported stateful adapter checkpoint format")
        if payload.get("memory_mode") != self.memory_mode:
            raise ValueError("memory mode changed across resume")
        raw_states = payload.get("stream_states")
        if not isinstance(raw_states, Mapping):
            raise ValueError("stateful adapter checkpoint lacks stream states")
        if not raw_states:
            self.reset()
        elif self.state_from_dict is None:
            raise ValueError("restoring active streams requires the model's state_from_dict")
        else:
            self.store.load_state_dict(raw_states, self.state_from_dict)

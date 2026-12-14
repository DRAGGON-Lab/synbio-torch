"""Lifetime and checkpointing of recurrent state keyed by logical stream."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, Self

import torch


class StreamState(Protocol):
    def detach(self) -> Self: ...

    def to(self, device: torch.device) -> Self: ...

    def state_dict(self) -> dict[str, object]: ...


StateLoader = Callable[[Mapping[str, object]], StreamState]


class StreamStateStore:
    """Acquire a whole window together and publish detached states only on success."""

    def __init__(self) -> None:
        self.active: dict[str, StreamState] = {}

    def acquire(
        self,
        ids: Sequence[str],
        starts: Sequence[bool],
        initial_state: Callable[[], StreamState],
        device: torch.device,
    ) -> list[StreamState]:
        if len(set(ids)) != len(ids):
            raise ValueError("a window cannot contain a stream twice")
        states = []
        for key, start in zip(ids, starts, strict=True):
            if start:
                if key in self.active:
                    raise RuntimeError(f"stream {key!r} attempted to inherit existing state")
                states.append(initial_state())
            else:
                if key not in self.active:
                    raise RuntimeError(f"continuing stream {key!r} has no state")
                states.append(self.active[key].to(device))
        return states

    def commit(self, ids: Sequence[str], ends: Sequence[bool], states: Sequence[StreamState]) -> None:
        if not len(ids) == len(ends) == len(states):
            raise ValueError("stream metadata and replacement states must align")
        for key, end, state in zip(ids, ends, states):
            if end:
                self.active.pop(key, None)
            else:
                self.active[key] = state.detach()

    def state_dict(self) -> dict[str, object]:
        return {key: state.state_dict() for key, state in sorted(self.active.items())}

    def load_state_dict(self, payload: Mapping[str, object], restore: StateLoader) -> None:
        restored = {}
        for key, value in payload.items():
            if not isinstance(key, str) or not isinstance(value, Mapping):
                raise ValueError("invalid stream-state checkpoint entry")
            restored[key] = restore(value)
        self.active = restored

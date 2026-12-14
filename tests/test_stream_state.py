"""The engine can schedule a stateful model without any TITANS-specific fields."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from synbiotorch.engine.stateful import StatefulCausalBatchAdapter


@dataclass
class Counter:
    count: int

    def to(self, device):
        return self

    def detach(self):
        return Counter(self.count)

    def state_dict(self):
        return {"count": self.count}


class CountingModel(nn.Module):
    def initial_state(self):
        return Counter(0)

    def state_from_dict(self, payload):
        return Counter(payload["count"])

    def forward_segment(self, input_ids, states, *, valid_mask, memory_mode):
        assert len(states) == len(input_ids)
        updated = [Counter(state.count + 1) for state in states]
        counts = torch.tensor([state.count for state in updated])
        logits = counts[:, None, None].expand(-1, input_ids.shape[1], 1)
        return SimpleNamespace(logits=logits, states=updated)


def _batch(ids, counts, starts, ends):
    return {
        "stream_ids": ids,
        "input_ids": torch.ones((len(ids), 2, 4), dtype=torch.long),
        "valid_mask": torch.ones((len(ids), 2, 4), dtype=torch.bool),
        "segment_counts": torch.tensor(counts),
        "start_of_stream": torch.tensor(starts),
        "end_of_stream": torch.tensor(ends),
    }


def test_uneven_windows_carry_by_identity_and_skip_absent_segments():
    model = CountingModel()
    adapter = StatefulCausalBatchAdapter()
    initial = _batch(("a", "b"), [1, 2], [True, True], [True, False])
    logits = adapter.forward(model, initial)
    assert logits[:, :, 0, 0].tolist() == [[1, 0], [1, 2]]
    assert set(adapter.stream_states) == {"b"}
    restored = StatefulCausalBatchAdapter(state_from_dict=model.state_from_dict)
    restored.load_state_dict(adapter.state_dict())
    final = _batch(("b", "c"), [2, 1], [False, True], [True, True])
    assert restored.forward(model, final)[:, :, 0, 0].tolist() == [[3, 4], [1, 0]]
    assert not restored.stream_states


def test_duplicate_ids_and_missing_continuations_fail_without_mutating_state():
    model = CountingModel()
    adapter = StatefulCausalBatchAdapter()
    adapter.forward(model, _batch(("a",), [1], [True], [False]))
    before = adapter.state_dict()
    with pytest.raises(ValueError, match="twice"):
        adapter.forward(model, _batch(("a", "a"), [1, 1], [False, False], [True, True]))
    with pytest.raises(RuntimeError, match="no state"):
        adapter.forward(model, _batch(("a", "b"), [1, 1], [False, False], [True, True]))
    assert adapter.state_dict() == before

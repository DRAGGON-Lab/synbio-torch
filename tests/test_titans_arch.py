"""TITANS architecture selection, causal timing and explicit memory state."""

import pytest
import torch
import yaml
from pydantic import ValidationError

from synbiotorch.config import ArchConfig, ModelConfig, RunConfig, TaskConfig, TitansArch
from synbiotorch.exceptions import ConfigError
from synbiotorch.models import build_model, requires_fixed_length
from synbiotorch.models.titans import TitansCausalLM


def _model(variant: str) -> TitansCausalLM:
    arch = TitansArch(variant=variant, num_layers=2, num_attention_heads=2, segment_length=8, memory_expansion_factor=2)
    config = ModelConfig(arch=arch, hidden_size=8)
    assert not requires_fixed_length(config)
    model = build_model(config, TaskConfig(kind="causal"), vocab_size=16, pad_token_id=0)
    assert isinstance(model, TitansCausalLM)
    return model


def test_only_active_architecture_fields_survive_resolution():
    run = {
        "corpus": {"source": "synthetic"},
        "task": {"kind": "causal"},
        "tokenizer": {"kind": "nonoverlap_kmer"},
        "train": {"max_steps": 2, "amp": False, "precision": "fp32"},
    }
    config = RunConfig.model_validate({**run, "model": {"arch": {"family": "titans", "segment_length": 8}}})
    assert config.stream.enabled
    resolved = yaml.safe_load(config.to_yaml())
    assert resolved["model"] == {
        "arch": TitansArch(segment_length=8).model_dump(),
        "hidden_size": 768,
        "from_scratch": True,
    }
    assert RunConfig.model_validate(resolved) == config
    assert "titans" not in ModelConfig().model_dump()

    # Earlier resolved files contained a default (unused) BERT architecture.
    legacy = {
        "kind": "titans",
        "titans": {"segment_length": 8},
        "arch": ArchConfig().model_dump(),
        "from_scratch": False,
    }
    assert RunConfig.model_validate({**run, "model": legacy}) == config
    with pytest.raises(ConfigError, match="only model.arch"):
        ModelConfig.model_validate({**legacy, "arch": {"family": "conv"}})
    with pytest.raises(ConfigError, match="conflicts"):
        ModelConfig.model_validate({"kind": "transformers", "arch": {"family": "titans"}})
    with pytest.raises(ConfigError, match="encoder.kind"):
        RunConfig.model_validate({**resolved, "encoder": {"kind": "structure_aware"}})
    with pytest.raises(ConfigError, match="stream.enabled"):
        RunConfig.model_validate({**resolved, "stream": {"enabled": False}})


@pytest.mark.parametrize("field", ["model_type", "num_hidden_layers", "pooling"])
def test_titans_rejects_transformer_settings(field):
    with pytest.raises(ValidationError, match=field):
        ModelConfig.model_validate({"arch": {"family": "titans", field: 1}})


def test_titans_rejects_invalid_architectures_and_tasks():
    with pytest.raises(ConfigError, match="segment_length"):
        TitansArch(segment_length=0)
    with pytest.raises(ConfigError, match="divisible"):
        ModelConfig(hidden_size=7, arch=TitansArch())
    with pytest.raises(ConfigError, match="backbone"):
        ModelConfig(backbone="ignored", arch=TitansArch())
    with pytest.raises(ConfigError, match="causal"):
        build_model(ModelConfig(arch=TitansArch()), TaskConfig(kind="supervised"))


@pytest.mark.parametrize("variant", ["mac", "gated_mac"])
def test_when_a_write_can_affect_logits_and_gate_gradients(variant):
    torch.manual_seed(3)
    model = _model(variant)
    ids = torch.randint(1, 16, (1, 8))
    initial = model.initial_state()
    adaptive = model.forward_segment(ids, (initial,))
    frozen = model.forward_segment(ids, (initial,), memory_mode="frozen")
    bypass = model.forward_segment(ids, (initial,), memory_mode="none")
    assert bypass.states[0].blocks[0] is initial.blocks[0]
    for key, weight in initial.blocks[0].fast_weights.items():
        torch.testing.assert_close(frozen.states[0].blocks[0].fast_weights[key], weight)
    assert not torch.equal(frozen.logits, bypass.logits)
    gate = model.blocks[0].memory.gates.heads["in_projection"].weight
    grad = torch.autograd.grad(adaptive.logits.square().mean(), gate, allow_unused=True, retain_graph=True)[0]
    if variant == "mac":
        assert torch.equal(adaptive.logits, frozen.logits)
        assert grad is None
    else:
        assert not torch.equal(adaptive.logits, frozen.logits)
        assert grad is not None and grad.isfinite().all() and grad.any()

    second = model.forward_segment(ids, adaptive.states)
    second.logits.square().mean().backward()
    assert gate.grad is not None and gate.grad.isfinite().all() and gate.grad.any()


@pytest.mark.parametrize("variant", ["mac", "gated_mac"])
def test_no_future_leakage_and_finite_gradients_with_padding(variant):
    torch.manual_seed(17)
    model = _model(variant)
    ids = torch.randint(1, 16, (2, 8))
    ids[1, 5:] = 0
    changed = ids.clone()
    changed[0, 4:] = 1 + ids[0, 4:] % 15
    original = model.forward_segment(ids)
    modified = model.forward_segment(changed)
    torch.testing.assert_close(original.logits[0, :4], modified.logits[0, :4], rtol=0, atol=0)
    torch.testing.assert_close(original.logits[1], modified.logits[1], rtol=0, atol=0)
    original.logits[ids != 0].square().mean().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_gated_state_round_trip_preserves_separate_query_histories():
    torch.manual_seed(22)
    model = _model("gated_mac")
    ids = torch.randint(1, 16, (1, 8))
    state = model.forward_segment(ids).states[0].detach()
    block = state.blocks[0]
    assert block.output_query_history is not None
    assert not torch.equal(block.output_query_history, block.query_history)
    restored = model.state_from_dict(state.state_dict()).to("cpu")
    expected = model.forward_segment(ids, (state,))
    actual = model.forward_segment(ids, (restored,))
    torch.testing.assert_close(expected.logits, actual.logits, rtol=0, atol=0)
    other = _model("mac")
    with pytest.raises(ValueError, match="variant"):
        other.state_from_dict(state.state_dict())
    with pytest.raises(ValueError, match="variant"):
        other.forward_segment(ids, (state,))

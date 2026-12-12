"""Offline contracts and failure cases. No downloaded data or weights."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.promoteratlas2026.__main__ import main, parse_args, serialize
    from examples.promoteratlas2026.checkpoint import audit_bytes, expected_shapes, inspect_state
    from examples.promoteratlas2026.compatibility import fixture, validate_interface
    from examples.promoteratlas2026.data import Record, aligned, integrity, read_records, replay, score
    from examples.promoteratlas2026.provenance import Architecture, Pin, manifest
    from examples.promoteratlas2026.retrospective import difference, table


def test_unit(capsys):
    assert main(["UNIT"]) == 0
    assert json.loads(capsys.readouterr().out)["fixture_only"]
    with pytest.raises(SystemExit):
        parse_args(["UNIT", "--train"])
    with pytest.raises(SystemExit):
        parse_args(["CHECKPOINT_AUDIT"])
    with pytest.raises(ValidationError):
        Architecture.model_validate(dict(manifest().architecture.model_dump(), heads=4))
    with pytest.raises(ValidationError):
        Pin(sha256="invalid", size=10)


def test_missing(tmp_path, capsys):
    assert main(["CHECKPOINT_AUDIT", "--checkpoint", str(tmp_path / "promoteratlas-base.pt")]) == 1
    assert json.loads(capsys.readouterr().out)["errors"]


def test_interface():
    spec = manifest().architecture
    assert fixture(spec) == fixture(spec)
    x = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
    scores = [torch.ones(1, 8, 3, 3)] * 8
    logits, h = validate_interface(spec, x, (x, scores), return_latent=False)
    assert h is None and torch.equal(logits, x.transpose(1, 2))
    for inputs, out in [
        (x.double(), (x, scores)),
        (x, (x, scores[:1])),
        (x, (x, scores, x)),
        (x, (x[:, :, :1], scores)),
    ]:
        with pytest.raises(ValueError):
            validate_interface(spec, inputs, out, return_latent=len(out) == 3)


@pytest.mark.parametrize("expression", [True, False])
def test_state(expression):
    state = {k: torch.empty(shape, device="meta") for k, shape in expected_shapes(expression).items()}
    payload = dict(
        model_state_dict=state,
        config={"architecture": "DNATransformer"},
        normalization_params={"mean": 0.0, "std": 1.0},
    )
    report = inspect_state(payload, expression)
    assert report["compatible"] and report["parameter_count"] == sum(t.numel() for t in state.values()) - 64
    key = next(iter(state))
    state[key] = torch.ones(1, dtype=torch.int64)
    assert not inspect_state(payload, expression)["compatible"]
    state["extra"] = state.pop(key)
    report = inspect_state(payload, expression)
    assert report["missing_keys"] == [key] and report["unexpected_keys"] == ["extra"]
    with pytest.raises(ValueError):
        inspect_state({}, expression)


def test_pinned_load(monkeypatch):
    m = manifest()
    name = "promoteratlas-base.pt"
    stream = io.BytesIO()
    torch.save({"model_state_dict": {"unknown": torch.zeros(2)}}, stream)
    raw = stream.getvalue()
    pin = m.checkpoints[name].model_copy(update=dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
    monkeypatch.setitem(m.checkpoints, name, pin)
    result = audit_bytes(m, name, raw, "PromoterAtlas")
    assert result["unexpected_keys"] == ["unknown"] and not result["compatible"]
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("load before verification"))
    assert "SHA256" in audit_bytes(m, name, b"x" + raw[1:], "PromoterAtlas")["errors"][0]


def test_integrity():
    rows = [
        Record("001", "item1", 2, 1, "train"),
        Record("002", "item1", 3, 1, "test"),
        Record("003", "item1", 2, 1, "test"),
    ]
    report = integrity(rows, {"001", "002"})
    assert report == integrity(rows, {"002", "001"})
    assert report["duplicate_rows"] == report["train_test_inputs"] == report["conflicting_inputs"] == 1
    assert report["normalization_rows_by_split"]["test"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        integrity(rows + [Record("001", "item2", 2, 1, "test")], set())
    with pytest.raises(ValueError, match="unknown"):
        integrity(rows, {"missing"})


@pytest.mark.parametrize("raw", [b"", b"seq,promcalc_Tx,observed_logTxTxref\n1,,3", b"bad,columns\n1,2"])
def test_schema(raw):
    with pytest.raises(ValueError):
        read_records(raw, "fixture", 1, np.random.RandomState(42))


def test_metrics():
    y, x = aligned([("01", 1), ("02", 2), ("03", 3)], [("03", 1), ("01", 3), ("02", 2)])
    result = score(y, x)
    assert result == pytest.approx(dict(n=3, pearson_r=-1, r2=-3, mae=4 / 3, mse=8 / 3, rmse=np.sqrt(8 / 3)))
    assert score(y, np.ones(3))["pearson_r"] is None
    assert json.loads(serialize(score(np.ones(3), x)))["r2"] is None
    assert difference(0.2, 0) == {"relative": None, "absolute": 0.2}


@pytest.mark.parametrize("bad", [np.inf, np.nan, -np.inf])
def test_nonfinite(bad):
    with pytest.raises(ValueError):
        score(np.ones(1), np.array([bad]))
    with pytest.raises(ValueError):
        integrity([Record("1", "item", bad, 0, "train")], set())


@pytest.mark.parametrize("predictions", [[], [("1", 1)], [("01", 2), ("01", 3)]])
def test_alignment_errors(predictions):
    with pytest.raises(ValueError):
        aligned([("01", 1)], predictions)


def test_aggregate():
    header = b"Architecture,Train Dataset,Test Dataset,N,Pearson r,MAE,MSE\n"
    row = b"model,a,b,20,0.7,1,2\n"
    assert table(header + row)["model", "a", "b"]["n"] == 20
    with pytest.raises(ValueError):
        table(header + row + row)


def test_replayed_order():
    rng = np.random.RandomState(42)
    first = replay(13, rng)
    second = replay(13, rng)
    assert np.flatnonzero(first == "test").tolist() == [3, 6]
    assert np.count_nonzero(first == "validation") == 1
    assert np.array_equal(first, replay(13, np.random.RandomState(42)))
    assert not np.array_equal(first, second)

"""Paired model and measurement checks using only synthetic numeric data."""

import gzip
from pathlib import Path

import numpy as np
import pytest

with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.benchmarks.urtecho2018.data import Dataset
    from examples.benchmarks.urtecho2018.ensemble import compare, reliability


def test_pairing_seed_order_and_no_target_leakage(monkeypatch):
    x = np.arange(40, dtype=float)[:, None]
    data = Dataset(np.arange(40).astype(str), x, 10 ** (x[:, 0] / 100), [])
    train, test = compare.halves(40, 1001)
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(40))
    data.y[test] = np.nan
    calls = []

    def fit(features, target, held, seed):
        np.testing.assert_array_equal(features, x[train])
        np.testing.assert_allclose(target, features[:, 0] / 100, atol=1e-12)
        np.testing.assert_array_equal(held, x[test])
        calls.append(seed)
        return np.full(len(held), seed / 100), {}

    monkeypatch.setattr(compare, "fit_network", fit)
    predictions, mean, timing = compare.fit_members(data, train, test, 3)
    assert calls == [45, 46, 42, 43, 44]
    np.testing.assert_allclose(predictions[0], 0.42)
    np.testing.assert_allclose(mean, 0.44)
    assert timing["baseline_seconds"] == timing["members"][2]["seconds"]
    assert timing["ensemble_seconds"] >= timing["baseline_seconds"]


def test_compare_scales_and_paired_bootstrap():
    y = np.linspace(0, 1, 100)
    members = np.stack([y + 1, y - 1])
    result = compare.compare(10**y, members, members.mean(axis=0))
    assert result["ensemble"]["raw"]["rmse"] == pytest.approx(0)
    assert result["delta"]["log10"]["r2"] == pytest.approx(1 / np.var(y))
    assert result["delta"]["log10"]["rmse"] == pytest.approx(-1)
    result["timing"] = dict(baseline_seconds=1.0, ensemble_seconds=5.0)
    stats = compare.summarize([result, result], draws=101)
    assert stats["log10"]["r2"]["wins"] == 2
    assert stats["raw"]["rmse"]["wins"] == 2
    assert stats["timing"]["median_paired_ratio"] == 5
    assert stats["log10"]["r2"]["split_mean_ci95"] == pytest.approx([1 / np.var(y)] * 2)
    assert compare.paired_interval(y, y, y, draws=101) == [0, 0]
    low, high = compare.paired_interval(y, y + 1, y, draws=101)
    assert 0 < low < high


def test_training_only_pilot(monkeypatch):
    data = Dataset(np.arange(100).astype(str), np.arange(100)[:, None], np.linspace(1, 3, 100), [])
    primary, held = compare.halves(100, 42)
    calls = []

    def fake_fit(data, train, test, rotation):
        assert not set(train) & set(test)
        assert not set(train) & set(held)
        if len(calls) < 5:
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.sort(primary))
        else:
            np.testing.assert_array_equal(test, held)
        calls.append(test)
        predicted = np.repeat(data.x[test].T / 100, 5, axis=0)
        return predicted, predicted.mean(axis=0), {}

    monkeypatch.setattr(compare, "fit_members", fake_fit)
    arrays = {}
    compare.replay(data, arrays)
    np.testing.assert_array_equal(np.sort(np.concatenate(calls[:5])), np.sort(primary))
    np.testing.assert_allclose(arrays["validation_predictions"][0], primary / 100)
    assert len(calls) == 6


def test_audit_counts_and_zero_handling(tmp_path):
    mapping = tmp_path / "map.gz"
    counts = tmp_path / "counts.gz"
    mapping.write_bytes(gzip.compress(b"barcode most_common name\n1 - v1\n2 - v1\n3 - v2\n4 - v3\n"))
    header = "barcode " + " ".join("rLP5_min_" + s for s in reliability.SAMPLES)
    rows = "\n1 1 2 1 4 1 NA 1 2\n2 1 2 1 4 1 NA 1 2\n3 1 1 2 4 1 6 1 4\n4 1 1 3 5 1 7 1 8\n"
    counts.write_bytes(gzip.compress((header + rows).encode()))
    values, meta = reliability.aggregate(np.array(["v1", "v2", "v3"]), mapping, counts)
    assert meta == dict(mapped_keys=4, matched_keys=4)
    np.testing.assert_allclose(values[0], [1, 2, 0, 2])
    report = reliability.agreement(np.array([3.5, 13, 19]) / 3, values)
    assert report["matched"] == 3
    assert report["positive_all_replicates"] == 2
    assert report["zero_counts_by_replicate"] == [0, 0, 1, 0]
    counts.write_bytes(gzip.compress((header + rows + "1 1 1 1 1 1 1 1 1\n").encode()))
    with pytest.raises(ValueError, match="Duplicate"):
        reliability.aggregate(np.array(["v1"]), mapping, counts)

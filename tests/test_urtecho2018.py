"""Offline checks using artificial category indices and numeric responses."""

import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.benchmarks.urtecho2018 import data, prepare
    from examples.benchmarks.urtecho2018.reproduction import baselines, evaluate, models, train


def row(indices, target):
    values = [levels[i] for i, levels in zip(indices, data.LEVELS.values(), strict=True)]
    return " ".join(["_".join(values), *values, str(target)])


def archive(*rows):
    return gzip.compress(("\n".join([" ".join(data.HEADER), *rows]) + "\n").encode())


def test_schema_and_fixed_encoding():
    ref = row([0] * 5, 1)
    second = row([1] * 5, 2)
    missing = row([2] * 5, "NA")
    d = data.parse(archive(ref, second, missing))
    assert d.missing == [missing.split()[0]]
    assert d.names.tolist() == [ref.split()[0], second.split()[0]]
    assert d.y.tolist() == [1, 2]
    assert d.x.shape == (2, 30)
    assert not d.x[0].any()
    assert np.flatnonzero(d.x[1]).tolist() == [0, 2, 9, 16, 23]
    np.testing.assert_array_equal(data.parse(archive(second)).x[0], d.x[1])
    with pytest.raises(ValueError, match="header"):
        data.parse(gzip.compress(b"name target\n"))
    with pytest.raises(ValueError, match="duplicate"):
        data.parse(archive(ref, ref))
    with pytest.raises(ValueError, match="identifier"):
        data.parse(archive("other" + ref))
    with pytest.raises(ValueError, match="unknown"):
        data.parse(archive(ref.replace("noUP", "unknown")))
    with pytest.raises(ValueError, match="seven"):
        data.parse(archive(ref.rsplit(" ", 1)[0]))


@pytest.mark.parametrize("target", ["NaN", "inf", 0, -1, "bad"])
def test_bad_target(target):
    with pytest.raises(ValueError):
        data.parse(archive(row([0] * 5, target)))


def test_resampling():
    draws = list(prepare.partitions(200, 42))
    assert len(draws) == 201
    assert len({meta["seed"] for meta, _, _ in draws}) == 201
    for (meta, fit, test), (again, x, y) in zip(draws, prepare.partitions(200, 42), strict=True):
        assert meta == again
        np.testing.assert_array_equal(fit, x)
        np.testing.assert_array_equal(test, y)
        pool = draws[0][1] if meta["key"].startswith("training_") else np.arange(200)
        assert len(fit) == len(pool) * meta["percent"] // 100
        np.testing.assert_array_equal(np.sort(np.r_[fit, test]), np.sort(pool))
    assert not np.array_equal(draws[1][1], draws[2][1])


def test_linear_models_and_sequential_ss():
    x = np.zeros((8, 30))
    x[:, 2] = [0, 0, 1, 1] * 2
    x[:, 16] = [0, 1, 0, 1] * 2
    y = 2 + x[:, 2] + 3 * x[:, 16]
    pred, details = baselines.least_squares(x, y, x, False)
    assert details == dict(parameters=31, rank=3)
    np.testing.assert_allclose(pred, y)
    y += 4 * x[:, 2] * x[:, 16]
    pred, details = baselines.least_squares(x, y, x, True)
    assert details == dict(parameters=80, rank=4)
    np.testing.assert_allclose(pred, y)
    result = baselines.anova(baselines.terms(x, True), y)
    assert result["core_percent"] == pytest.approx(100)
    assert result["sum_squares"][baselines.INTERACTION] == pytest.approx(8)
    assert sum(result["percent"].values()) == pytest.approx(100)


def test_network_and_penalty():
    net = models.network(42)
    x = torch.ones(5, 30, dtype=torch.float64)
    y = torch.ones(5, dtype=torch.float64)
    assert net(x).shape == (5, 1)
    assert sum(p.numel() for p in net.parameters()) == 321
    assert torch.equal(net(x), models.network(42)(x))
    loss = models.objective(net, x, y)
    expected = (net(x) - 1).square().sum() + 0.01 * torch.cat([p.flatten() for p in net.parameters()]).square().sum()
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_scales_and_metrics():
    y = np.array([1.0, 10.0, 100.0])
    for result in evaluate.score(y, np.array([0.0, 1.0, 2.0]), "log10").values():
        assert result["r2"] == 1 and result["rmse"] == 0
    result = evaluate.metrics(np.arange(3), np.arange(3) + 2)
    assert result == dict(r2=-5, pearson=1, pearson_squared=1, rmse=2, mae=2)
    assert evaluate.metrics(y, np.ones(3))["pearson"] is None


def test_cpu_workflow(tmp_path):
    local = tmp_path / "synthetic.gz"
    directory, output = tmp_path / "data", tmp_path / "run"
    categories = np.unravel_index(np.arange(100), [len(levels) for levels in data.LEVELS.values()])
    rows = [row(ids, i + 1) for i, ids in enumerate(zip(*categories))]
    local.write_bytes(archive(*rows))
    with pytest.warns(UserWarning, match="100 measured"):
        first = prepare.prepare(directory, local, 42)
        assert prepare.prepare(directory, None, 42) == first
    train.train(directory, output, primary_only=True, iterations=3)
    report = evaluate.evaluate(output)
    assert len(report["fits"]) == 5
    with np.load(output / "predictions.npz") as saved:
        test = saved["primary_test"]
        assert saved["names"][test].tolist() == [rows[i].split()[0] for i in test]
        original = {fit["model"]: saved["primary_" + fit["model"]] for fit in report["fits"]}
        for fit in report["fits"]:
            assert fit["n_train"] == fit["n_test"] == 50
            pred = original[fit["model"]]
            assert np.isfinite(pred).all()
            assert fit["metrics"] == evaluate.score(saved["observed"][test], pred, fit["scale"])
    # Changing only held-out targets must not alter the fitted models.
    for i in test:
        rows[i] = rows[i].rsplit(" ", 1)[0] + " 1000"
    local.write_bytes(archive(*rows))
    with pytest.warns(UserWarning):
        prepare.prepare(directory, local, 42)
    train.train(directory, output, primary_only=True, iterations=3)
    with np.load(output / "predictions.npz") as saved:
        for model, pred in original.items():
            np.testing.assert_allclose(saved["primary_" + model], pred)
    (directory / "splits.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="assignments"):
        train.train(directory, output, primary_only=True)

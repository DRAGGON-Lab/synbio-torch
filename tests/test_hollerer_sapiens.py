"""Numerical checks. No network, real observations, accelerator or pretrained weights."""

import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from synbiotorch.tasks.supervised import SupervisedTask

with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.benchmarks.hollerer2020 import compare
    from examples.benchmarks.hollerer2020.sapiens import data, evaluate, probability, train


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(previous)


def test_softplus_boundary_and_gradients():
    raw = torch.tensor([[-100.0, 2.0], [1.0, -3.0], [0.0, 0.0]], requires_grad=True)
    y = torch.tensor([0.0, 1.0, 0.5])
    before = y.clone()
    shapes = probability.positive(raw)
    assert (shapes > 0).all()
    loss = probability.nll(shapes, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    torch.testing.assert_close(y, before)
    with pytest.raises(ValueError):
        probability.nll(shapes, y[:, None])
    with pytest.raises(ValueError):
        probability.positive(torch.ones(2, 1))


def test_beta_moments_and_nll():
    params = torch.tensor([[2.0, 3.0]], dtype=torch.float64)
    mean, var = probability.moments(params)
    assert mean.item() == pytest.approx(0.4)
    assert var.item() == pytest.approx(0.04)
    assert probability.nll(params, torch.tensor([0.5], dtype=torch.double)).item() == pytest.approx(-math.log(1.5))
    for count in (1, 5, 10):
        mixed = probability.mixture(params.repeat(count, 1, 1))
        assert mixed["between"].item() == 0
        torch.testing.assert_close(mixed["total"], var)


def test_mixture_density_and_intervals():
    # The equal mixture of Beta(1,2) and Beta(2,1) is uniform.
    params = torch.tensor([[[1.0, 2.0]], [[2.0, 1.0]]], dtype=torch.double)
    stats = probability.mixture(params)
    assert stats["mean"].item() == pytest.approx(0.5)
    assert stats["within"].item() == pytest.approx(1 / 18)
    assert stats["between"].item() == pytest.approx(1 / 36)
    assert stats["total"].item() == pytest.approx(1 / 12)
    assert stats["std"].item() == pytest.approx(math.sqrt(1 / 12))
    assert probability.nll(params, torch.tensor([0.1], dtype=torch.double)).item() == pytest.approx(0)
    lo, hi, covered = probability.intervals(
        params.numpy().repeat(3, axis=1), np.array([0, 0.3, 1]), np.array([0.5, 0.9])
    )
    np.testing.assert_allclose(lo[0], [0.25, 0.05], atol=1e-11)
    np.testing.assert_allclose(hi[0], [0.75, 0.95], atol=1e-11)
    assert covered[:, 0].tolist() == [False, True, False]
    # Distinct modes. Density of the mixture at 1/2 is 4*(1/2)^3.
    bimodal = torch.tensor([[[4.0, 1.0]], [[1.0, 4.0]]], dtype=torch.double)
    assert probability.nll(bimodal, torch.tensor([0.5])).item() == pytest.approx(math.log(2))
    lo, hi, _ = probability.intervals(bimodal.numpy(), np.array([0.5]), np.array([0.9]))
    for endpoint, expected in ((lo, 0.05), (hi, 0.95)):
        x = endpoint.item()
        assert (x**4 + 1 - (1 - x) ** 4) / 2 == pytest.approx(expected)


def test_bounded_metrics_and_seeded_bootstrap():
    y = np.array([0.0, 0.5, 1.0])
    estimate = np.array([0.25, 0.5, 0.75])
    scores = evaluate.point(y, estimate)
    assert scores["r2"] == pytest.approx(0.75)
    assert scores["within_twofold"] == pytest.approx(2 / 3)
    assert evaluate.bootstrap(y, estimate, 50) == evaluate.bootstrap(y, estimate, 50)
    assert evaluate.point(np.ones(3), estimate)["r2"] is None


def test_align_by_id():
    ids = np.array(["x", "y"])
    shapes = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = probability.align(ids, [(ids, shapes), (ids[::-1], shapes[::-1])])
    torch.testing.assert_close(result[0], result[1])
    for bad in (["x", "x"], ["x", "z"], ["x"]):
        with pytest.raises(ValueError):
            probability.align(ids, [(np.array(bad), shapes)])
    with pytest.raises(ValueError):
        probability.align(ids, [(ids, np.zeros_like(shapes))])


@pytest.mark.parametrize(
    "values,message",
    [
        ([0.0], "aligned"),
        ([0.1, np.nan], "finite"),
        ([0.0, 1.1], "finite"),
        ([-0.1, 0.0], "finite"),
        ([np.inf, 0.0], "finite"),
        ([0.0, 1.0], "alphabet"),
    ],
)
def test_validation(values, message):
    with pytest.raises(ValueError, match=message):
        data.validate(np.array(["?", "!" * 17]), np.array(values), np.array(["other"]), np.ones(1))


def test_duplicate_and_leakage():
    with pytest.raises(ValueError, match="duplicate"):
        data.validate(np.array(["x", "x"]), np.ones(2), np.array(["y"]), np.ones(1))
    with pytest.raises(ValueError, match="leakage"):
        data.validate(np.array(["x"]), np.ones(1), np.array(["x"]), np.ones(1))


def test_corrupt_cache_fails_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(data.original, "DATA_DIR", tmp_path)
    for name in data.original.ARRAYS:
        (tmp_path / name).write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        data.dataset("reproduction")


def test_historical_order_and_checksum(monkeypatch):
    ids, y = np.arange(6), np.linspace(0, 1, 6)
    monkeypatch.setattr(data, "TRAIN", 4)
    for name, idx in (("train", slice(4)), ("validation", slice(4, None))):
        for key, arr in (("sequences", ids), ("targets", y)):
            buf = io.BytesIO()
            np.save(buf, arr[idx])
            monkeypatch.setitem(data.SPLIT_HASHES, f"{key}_{name}.npy", hashlib.sha256(buf.getvalue()).hexdigest())
    fit, valid = data.recover_split(ids, y)
    assert ids[fit].tolist() == [0, 1, 2, 3] and ids[valid].tolist() == [4, 5]
    with pytest.raises(ValueError, match="assignment"):
        data.recover_split(ids, y[::-1])


@pytest.mark.parametrize("number,expected", [(1, 229698), (2, 7177218)])
def test_reference_shapes_and_penalty(number, expected):
    spec = train.configuration("reproduction", 1, number)["members"][0]
    net = train.build(spec, torch.device("cpu"))
    assert sum(p.numel() for p in net.parameters()) == expected
    x = torch.randn(2, 4, 17)
    shapes = net(x)
    assert shapes.shape == (2, 2) and (shapes > 0).all()
    assert net.blocks[0].path[0].padding == ((4, 4) if number == 1 else (4, 5))
    net.penalty().backward()
    assert net.heads[0][0].weight.grad is not None
    assert net.heads[0][-1].weight.grad is None
    assert net.blocks[0].skip[0].weight.grad is not None
    assert net.blocks[0].skip[0].bias.grad is None


def test_existing_mse_is_unchanged():
    task = SupervisedTask(objective="regression")
    pred = torch.tensor([0.0, 0.25])
    y = torch.tensor([1.0, 0.5])
    assert task.loss(pred, y).item() == pytest.approx((1 + 0.25**2) / 2)


def test_group_checkpoint_smoke(tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    cfg = train.configuration("smoke", 10)

    def no_download():
        pytest.fail("smoke must not access published observations")

    monkeypatch.setattr(data.original, "_ensure_arrays", no_download)
    state = train.train(tmp_path, cfg, cpu)
    report = evaluate.evaluate(tmp_path, cpu)
    assert report["mode"] == "smoke" and "published_reference" not in report
    assert set(report["measured"]) == {"one", "five", "one_b", "five_b", "ten"}
    rows, _ = data.dataset("smoke")
    with pytest.raises(ValueError, match="complete ten-member reproduction"):
        compare.compare(tmp_path)
    for group, entry in report["measured"].items():
        best = state["best"][group]
        assert best["epoch"] == max(state["history"], key=lambda r: r["validation_r2"][group])["epoch"]
        with np.load(tmp_path / entry["predictions"]) as a:
            np.testing.assert_array_equal(a["observed"], rows["test"].y)
            np.testing.assert_array_equal(a["ids"], rows["test"].ids)
            np.testing.assert_allclose(a["within"] + a["between"], a["total"])
            assert a["parameters"].shape == (entry["members"], 16, 2)
            assert np.isfinite(entry["clipped_nll"])
    with pytest.raises(FileExistsError):
        train.train(tmp_path, cfg, cpu)
    state["dataset"]["fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="metadata"):
        evaluate.restore(tmp_path / "ten.pt", state, "ten")
    (tmp_path / "ten.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="hash"):
        evaluate.restore(tmp_path / "ten.pt", state, "ten")


def test_coverage_summary():
    curve = [dict(nominal=i / 10, coverage=i / 10) for i in range(1, 11)]
    curve[0]["coverage"] = 0.19
    curve.append(dict(nominal=0.95, coverage=0.5))
    assert compare.gap(curve) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Duplicate"):
        compare.gap(curve + curve)


def test_audit_requires_ordered_test_rows(tmp_path):
    path = tmp_path / "fixture.npz"
    y = np.array([0.0, 0.5, 1.0])
    np.savez(path, ids=["rbs_test_1", "rbs_test_0", "rbs_test_2"], observed=y, parameters=np.ones((1, 3, 2)))
    with pytest.raises(ValueError, match="alignment"):
        compare.audit_group(path, {"members": 1}, y)

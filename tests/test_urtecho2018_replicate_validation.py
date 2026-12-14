"""Offline replicate holdout and interval checks on numerical fixtures."""

from pathlib import Path

import numpy as np
import pytest

with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.benchmarks.urtecho2018.replicate_validation import validate


def test_four_fold_roles():
    splits = list(validate.partitions(102))
    for train, cal, test in splits:
        np.testing.assert_array_equal(np.sort(np.r_[train, cal, test]), np.arange(102))
    for role in (1, 2):
        np.testing.assert_array_equal(np.sort(np.concatenate([s[role] for s in splits])), np.arange(102))
    for left, right in zip(splits, validate.partitions(102), strict=True):
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b)


def test_finite_sample_radius_and_zeros():
    errors = validate.absolute_error(np.array([10.0, 0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(errors, [1.0, np.inf, 2.0])
    assert validate.radius(np.arange(1, 101)[::-1], 90) == 91
    assert validate.radius(np.arange(1, 101), 95) == 96
    assert np.isinf(validate.radius(errors, 95))
    with pytest.raises(ValueError):
        validate.absolute_error(np.array([-1.0]), np.array([1.0]))


def test_held_out_replicate_and_test_rows_do_not_affect_fit_or_radii(monkeypatch):
    x = np.linspace(0.1, 1, 120)
    bio = np.stack([x, 2 * x, 4 * x], axis=1)
    data = validate.Dataset(np.arange(120).astype(str), x[:, None], np.full(120, np.nan), [])
    calls = []

    def fit(fitting, train, held, rotation):
        assert np.isnan(fitting.y[held]).all()
        assert not set(train) & set(held)
        if len(calls) < 12:
            rep = len(calls) // 4
            np.testing.assert_allclose(fitting.y[train], np.delete(bio, rep, axis=1)[train].mean(axis=1))
        calls.append(rotation)
        predictions = np.tile(np.log10(fitting.y[train].mean()) + x[held], (5, 1))
        return predictions, predictions.mean(axis=0), {}

    monkeypatch.setattr(validate, "fit_members", fit)
    original, runs = validate.cross_fit(data, bio)
    assert len(runs) == 12
    changed = bio.copy()
    changed[:, 1] *= 100
    second, _ = validate.cross_fit(data, changed)
    for key in ("member_log10", "radii"):
        np.testing.assert_array_equal(original[key][1], second[key][1])
    changed[original["test_0"]] *= 100
    third, _ = validate.cross_fit(data, changed)
    np.testing.assert_array_equal(original["radii"][1, 0], third["radii"][1, 0])
    test = original["test_0"]
    np.testing.assert_array_equal(original["member_log10"][1][:, test], third["member_log10"][1][:, test])


def test_bootstrap_resamples_variants_jointly():
    rng = np.random.default_rng(5)
    bio = rng.uniform(0.1, 1, (80, 3))
    bio[5, 1] = 0
    left, right = rng.normal(size=(2, 3, len(bio)))
    change = []
    for idx in np.random.default_rng(3002).integers(len(bio), size=(111, len(bio))):
        deltas = []
        for rep in range(3):
            valid = idx[bio[idx, rep] > 0]
            y = np.log10(bio[valid, rep])

            def r2(pred):
                return 1 - np.mean((pred - y) ** 2) / np.var(y)

            deltas.append(r2(right[rep, valid]) - r2(left[rep, valid]))
        change.append(np.mean(deltas))
    np.testing.assert_allclose(validate.paired_bootstrap(bio, left, right, 111), np.quantile(change, [0.025, 0.975]))


def test_coverage_retains_zero_and_respects_fold_specific_radius():
    y = np.linspace(0.1, 1, 100)
    bio = np.column_stack([y, y, y])
    bio[0, 0] = 0
    arrays = dict(
        biological=bio,
        member_log10=np.tile(np.log10(y) + 0.2, (3, 5, 1)),
        fold=np.arange(100) % 4,
        radii=np.full((3, 4, 2, 2, 2), 0.3),
    )
    arrays["radii"][1, 2, 1, 0, 0] = 0.1
    summary = validate.summarize(arrays, draws=80)
    assert summary["scores"][0]["n_raw"] == 100
    assert summary["scores"][0]["n_log10"] == 99
    assert summary["paired_ci95"] == pytest.approx([0, 0])
    for item in summary["intervals"]:
        special = (item["model"], item["calibration"], item["nominal_percent"]) == ("ensemble", "mean", 90)
        assert item["total"] == 300
        assert item["covered"] == (274 if special else 299)

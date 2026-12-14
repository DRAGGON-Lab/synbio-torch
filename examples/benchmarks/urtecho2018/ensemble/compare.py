"""Replay the pilot and measure paired changes on new random partitions."""

import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..data import DATA, EXPECTED_SHA256, FILE, RUN, Dataset, digest, parse, write_json
from ..reproduction.evaluate import score
from ..reproduction.models import fit_network

SEEDS = (42, 43, 44, 45, 46)
DRAWS = 10000
OUTPUT = RUN / "phase2"


def halves(n: int, seed: int):
    order = np.random.default_rng(seed).permutation(n)
    return np.split(order, [round(n / 2)])


def compare(y: np.ndarray, predictions: np.ndarray, average: np.ndarray) -> dict:
    baseline = score(y, predictions[0], "log10")
    ensemble = score(y, average, "log10")
    delta = {
        scale: {m: ensemble[scale][m] - baseline[scale][m] for m in ("r2", "rmse", "mae")} for scale in ("log10", "raw")
    }
    return dict(baseline=baseline, ensemble=ensemble, delta=delta)


def fit_members(data: Dataset, train: np.ndarray, test: np.ndarray, rotation: int):
    x, y, held = data.x[train], np.log10(data.y[train]), data.x[test]
    predictions = np.empty((len(SEEDS), len(test)))
    times = []
    for position in range(len(SEEDS)):
        index = (rotation + position) % len(SEEDS)
        start = perf_counter()
        pred, details = fit_network(x, y, held, SEEDS[index])
        seconds = perf_counter() - start
        if pred.shape != (len(test),) or not np.isfinite(pred).all():
            raise ValueError("Invalid member predictions")
        predictions[index] = pred
        times.append(dict(seed=SEEDS[index], seconds=seconds, **details))
    start = perf_counter()
    average = predictions.mean(axis=0)
    combine = perf_counter() - start
    timing = dict(
        members=times,
        average_seconds=combine,
        baseline_seconds=next(m["seconds"] for m in times if m["seed"] == 42),
        ensemble_seconds=sum(m["seconds"] for m in times) + combine,
    )
    return predictions, average, timing


def limits(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def paired_interval(y: np.ndarray, left: np.ndarray, right: np.ndarray, draws: int = DRAWS) -> list[float]:
    """Percentile interval for change in R² with fixed fits, resampling aligned test rows."""
    rng = np.random.default_rng(2018)
    reduction = (y - left) ** 2 - (y - right) ** 2
    delta = []
    for start in range(0, draws, 100):
        idx = rng.integers(len(y), size=(min(100, draws - start), len(y)))
        var = np.var(y[idx], axis=1)
        if np.any(var == 0):
            raise ValueError("Constant target in bootstrap sample")
        delta.extend(reduction[idx].mean(axis=1) / var)
    return limits(np.asarray(delta))


def summarize(results: list[dict], draws: int = DRAWS) -> dict:
    rng = np.random.default_rng(2019)
    indices = rng.integers(len(results), size=(draws, len(results)))
    summary = {}
    for scale in ("log10", "raw"):
        summary[scale] = {}
        for metric in ("r2", "rmse", "mae"):
            left, right = (np.array([r[side][scale][metric] for r in results]) for side in ("baseline", "ensemble"))
            delta = right - left
            summary[scale][metric] = dict(
                baseline=left.mean(),
                ensemble=right.mean(),
                mean_delta=delta.mean(),
                sd_delta=delta.std(ddof=1),
                min_delta=delta.min(),
                max_delta=delta.max(),
                wins=int(np.sum(delta > 0 if metric == "r2" else delta < 0)),
                split_mean_ci95=limits(delta[indices].mean(axis=1)),
            )
    base, group = (np.array([r["timing"][side + "_seconds"] for r in results]) for side in ("baseline", "ensemble"))
    summary["timing"] = dict(
        median_baseline_seconds=np.median(base),
        median_ensemble_seconds=np.median(group),
        median_paired_ratio=np.median(group / base),
    )
    return summary


def replay(data: Dataset, arrays: dict) -> dict:
    train, test = halves(len(data.y), 42)
    folds = np.array_split(np.random.default_rng(2018).permutation(len(train)), 5)
    oof = np.full((len(SEEDS), len(train)), np.nan)
    fold_id = np.empty(len(train), dtype=int)
    validation = []
    for i, val in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(train)), val)
        pred, avg, _ = fit_members(data, train[fit], train[val], i)
        oof[:, val] = pred
        fold_id[val] = i
        validation.append(compare(data.y[train[val]], pred, avg))
    pred, avg, _ = fit_members(data, train, test, 0)
    arrays.update(
        primary_train=train,
        primary_test=test,
        validation_fold=fold_id,
        validation_predictions=oof,
        primary_predictions=pred,
    )
    holdout = compare(data.y[test], pred, avg)
    holdout["row_log10_delta_r2_ci95"] = paired_interval(np.log10(data.y[test]), pred[0], avg)
    return dict(validation=validation, pooled=compare(data.y[train], oof, oof.mean(axis=0)), holdout=holdout)


def run(directory: Path, output: Path) -> None:
    blob = (directory / FILE).read_bytes()
    if digest(blob) != EXPECTED_SHA256:
        raise ValueError("Phase 2 requires the verified Phase 1 GEO archive")
    data = parse(blob)
    output.mkdir(exist_ok=True, parents=True)
    arrays = dict(names=data.names, observed=data.y, member_seeds=np.array(SEEDS))
    pilot = replay(data, arrays)
    train, test = halves(len(data.y), 1001)
    # Discard one untimed pass before balancing all five execution positions.
    fit_network(data.x[train], np.log10(data.y[train]), data.x[test], 42)
    results = []
    for i, seed in enumerate(range(1001, 1031)):
        train, test = halves(len(data.y), seed)
        pred, avg, timing = fit_members(data, train, test, i)
        result = compare(data.y[test], pred, avg)
        result.update(split_seed=seed, n_train=len(train), n_test=len(test), timing=timing)
        results.append(result)
        arrays[f"{seed}_train"] = train
        arrays[f"{seed}_test"] = test
        arrays[f"{seed}_predictions"] = pred
        print(seed, result["delta"]["log10"]["r2"], flush=True)
    archive = output / "paired_predictions.npz"
    np.savez_compressed(archive, **arrays)
    report = dict(
        sha256=digest(blob),
        archive_sha256=digest(archive.read_bytes()),
        seeds=SEEDS,
        bootstrap_draws=DRAWS,
        split_bootstrap_seed=2019,
        row_bootstrap_seed=2018,
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        pilot=pilot,
        results=results,
        summary=summarize(results),
    )
    write_json(output / "paired_metrics.json", report)
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output)

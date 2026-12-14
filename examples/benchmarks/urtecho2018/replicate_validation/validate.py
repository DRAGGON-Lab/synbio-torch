"""Cross-fit the frozen Phase 2 comparison and audit prediction interval coverage."""

import argparse
import math
import platform
from pathlib import Path

import numpy as np
import torch

from ..data import DATA, EXPECTED_SHA256, FILE, RUN, Dataset, digest, parse, write_json
from ..ensemble.compare import SEEDS, fit_members
from ..ensemble.reliability import COUNTS, HASHES, MAPPING, aggregate, source
from ..reproduction.evaluate import metrics

LEVELS = (90, 95)
MODELS = ("baseline", "ensemble")
CALIBRATIONS = ("mean", "single")
DRAWS = 10000


def load(directory: Path) -> tuple[Dataset, np.ndarray]:
    blob = (directory / FILE).read_bytes()
    if digest(blob) != EXPECTED_SHA256:
        raise ValueError("Unexpected GEO archive")
    data = parse(blob)
    reps, _ = aggregate(data.names, source(directory, MAPPING), source(directory, COUNTS))
    bio = np.column_stack([reps[:, :2].mean(axis=1), reps[:, 2:]])
    if not np.allclose(bio.mean(axis=1), data.y, rtol=1e-9, atol=1e-12):
        raise ValueError("Replicate means differ from published measurements")
    return data, bio


def partitions(n: int):
    folds = np.array_split(np.random.default_rng(3001).permutation(n), 4)
    for k in range(4):
        train = np.concatenate([folds[(k + 2) % 4], folds[(k + 3) % 4]])
        yield train, folds[(k + 1) % 4], folds[k]


def absolute_error(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if np.any(y < 0) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Expected finite measurements and predictions, with nonnegative measurements")
    log_y = np.full(y.shape, -np.inf)
    np.log10(y, out=log_y, where=y > 0)
    return np.abs(log_y - pred)


def radius(errors: np.ndarray, percent: int) -> float:
    rank = math.ceil((len(errors) + 1) * percent / 100)
    if rank > len(errors):
        return math.inf
    return float(np.partition(errors, rank - 1)[rank - 1])


def cross_fit(data: Dataset, bio: np.ndarray) -> tuple[dict, list]:
    n = len(data.names)
    members = np.full((3, len(SEEDS), n), np.nan)
    fold_id = np.empty(n, dtype=int)
    # Axes are held-out replicate, fold, model, calibration target, nominal percentage.
    radii = np.empty((3, 4, len(MODELS), len(CALIBRATIONS), len(LEVELS)))
    arrays = dict(names=data.names, biological=bio, member_log10=members, fold=fold_id, radii=radii)
    runs = []
    for rep in range(3):
        available = np.delete(bio, rep, axis=1)
        target = available.mean(axis=1)
        for k, (train, cal, test) in enumerate(partitions(n)):
            if np.any(target[train] <= 0):
                raise ValueError("Nonpositive fitting mean")
            labels = np.full(n, np.nan)
            labels[train] = target[train]
            fitting = Dataset(data.names, data.x, labels, [])
            fold_id[test] = k
            arrays[f"train_{k}"] = train
            arrays[f"cal_{k}"] = cal
            arrays[f"test_{k}"] = test
            pred, avg, timing = fit_members(fitting, train, np.r_[cal, test], (4 * rep + k) % len(SEEDS))
            members[rep][:, test] = pred[:, len(cal) :]
            rng = np.random.default_rng([3003, rep, k])
            selected = rng.integers(2, size=len(cal))
            arrays[f"single_{rep}_{k}"] = selected
            arrays[f"cal_predictions_{rep}_{k}"] = pred[:, : len(cal)]
            for m, p in enumerate((pred[0], avg)):
                for c, y in enumerate((target[cal], available[cal, selected])):
                    err = absolute_error(y, p[: len(cal)])
                    radii[rep, k, m, c] = [radius(err, level) for level in LEVELS]
            runs.append(
                dict(
                    held_out=rep + 1,
                    fold=k,
                    n_train=len(train),
                    n_cal=len(cal),
                    n_test=len(test),
                    n_single_cal_zero=int(np.sum(available[cal, selected] == 0)),
                    timing=timing,
                )
            )
    if not np.isfinite(members).all() or not np.isfinite(radii).all():
        raise ValueError("Incomplete predictions or unbounded calibration interval")
    return arrays, runs


def paired_bootstrap(bio: np.ndarray, left: np.ndarray, right: np.ndarray, draws: int = DRAWS) -> list:
    """Use the same resampled variant positions in all three replicate comparisons."""
    rng = np.random.default_rng(3002)
    moments = []
    for y, a, b in zip(bio.T, left, right, strict=True):
        positive = y > 0
        z = np.zeros(len(y))
        z[positive] = np.log10(y[positive])
        z[positive] -= z[positive].mean()
        gain = np.zeros(len(y))
        gain[positive] = absolute_error(y[positive], a[positive]) ** 2 - absolute_error(y[positive], b[positive]) ** 2
        moments.append((positive, z, z**2, gain))
    changes = []
    for start in range(0, draws, 64):
        idx = rng.integers(len(bio), size=(min(64, draws - start), len(bio)))
        deltas = []
        for mask, z, squared, gain in moments:
            count = mask[idx].sum(axis=1)
            if (count < 2).any():
                raise ValueError("Insufficient positive measurements in bootstrap sample")
            ss = squared[idx].sum(axis=1) - z[idx].sum(axis=1) ** 2 / count
            if (ss <= 0).any():
                raise ValueError("Constant bootstrap target")
            deltas.append(gain[idx].sum(axis=1) / ss)
        changes.extend(np.mean(deltas, axis=0))
    return np.quantile(changes, [0.025, 0.975]).tolist()


def summarize(arrays: dict, draws: int = DRAWS) -> dict:
    bio = arrays["biological"]
    members = arrays["member_log10"]
    pred = (members[:, 0], members.mean(axis=1))
    scores = []
    for rep, y in enumerate(bio.T):
        positive = y > 0
        result = dict(held_out=rep + 1, n_raw=len(y), n_log10=int(positive.sum()))
        for name, p in zip(MODELS, pred, strict=True):
            result[name] = dict(raw=metrics(y, 10 ** p[rep]), log10=metrics(np.log10(y[positive]), p[rep, positive]))
        result["log10_r2_delta"] = result["ensemble"]["log10"]["r2"] - result["baseline"]["log10"]["r2"]
        scores.append(result)
    intervals = []
    for m, p in enumerate(pred):
        error = absolute_error(bio.T, p)
        for c, calibration in enumerate(CALIBRATIONS):
            for j, level in enumerate(LEVELS):
                half_width = arrays["radii"][:, :, m, c, j][:, arrays["fold"]]
                covered = error <= half_width
                intervals.append(
                    dict(
                        model=MODELS[m],
                        calibration=calibration,
                        nominal_percent=level,
                        covered=int(covered.sum()),
                        total=covered.size,
                        coverage=covered.mean(),
                        by_replicate=covered.mean(axis=1).tolist(),
                        mean_log10_width=2 * half_width.mean(),
                    )
                )
    return dict(
        scores=scores,
        intervals=intervals,
        mean_log10_r2={name: np.mean([r[name]["log10"]["r2"] for r in scores]) for name in MODELS},
        mean_log10_r2_delta=np.mean([r["log10_r2_delta"] for r in scores]),
        paired_ci95=paired_bootstrap(bio, *pred, draws),
    )


def run(directory: Path, output: Path) -> None:
    data, bio = load(directory)
    arrays, runs = cross_fit(data, bio)
    results = summarize(arrays)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "validation.npz"
    np.savez_compressed(archive, **arrays)
    report = dict(
        sha256={FILE: EXPECTED_SHA256, **HASHES},
        archive_sha256=digest(archive.read_bytes()),
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        member_seeds=SEEDS,
        fold_seed=3001,
        bootstrap_seed=3002,
        bootstrap_draws=DRAWS,
        calibration_seed_prefix=3003,
        runs=runs,
        **results,
    )
    write_json(output / "metrics.json", report)
    print(results["mean_log10_r2"], results["mean_log10_r2_delta"], results["paired_ci95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RUN / "phase3")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output)

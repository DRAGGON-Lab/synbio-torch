"""Integrity diagnostics for archived rows. Repeats are reported and retained."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from synbiotorch.tasks import SupervisedTask


@dataclass(frozen=True)
class Record:
    identifier: str
    identity: str
    target: float
    prediction: float
    split: str


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def replay(size: int, rng: np.random.RandomState) -> np.ndarray:
    # comprehensive_validation.py consumes one permutation per file, in ORDER.
    indices = rng.permutation(size)
    train = int(0.8 * size)
    end = train + int(0.1 * size)
    assignments = np.full(size, "test", dtype="U10")
    assignments[indices[:train]] = "train"
    assignments[indices[train:end]] = "validation"
    return assignments


def read_records(raw: bytes, dataset: str, size: int, rng: np.random.RandomState) -> list[Record]:
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    if next(reader, None) != ["seq", "promcalc_Tx", "observed_logTxTxref"]:
        raise ValueError(f"{dataset} unexpected CSV schema")
    assignments = replay(size, rng)
    records = []
    for i, row in enumerate(reader):
        identifier = f"{dataset}:{i}"
        if i >= size or len(row) != 3 or not all(row):
            raise ValueError(f"{identifier} missing or malformed fields")
        identity, prediction, target = row
        if len(identity) > 86 or set(identity) - set("ACGT"):
            raise ValueError(f"{identifier} invalid archived input")
        records.append(Record(identifier, identity, float(target), float(prediction), str(assignments[i])))
    if len(records) != size:
        raise ValueError(f"{dataset} unexpected observation count")
    return records


def integrity(rows: list[Record], statistics_ids: set[str]) -> dict:
    labels: dict[str, set[float]] = defaultdict(set)
    splits: dict[str, set[str]] = defaultdict(set)
    # Equal after upstream left padding iff these suffixes match (length already checked).
    padded: dict[str, set[str]] = defaultdict(set)
    seen = {}
    for row in rows:
        if not row.identifier or not row.identity or row.split not in {"test", "validation", "train"}:
            raise ValueError("Missing identity or invalid split")
        if row.identifier in seen:
            raise ValueError(f"Duplicate identifier or split overlap at {row.identifier}")
        if not np.isfinite([row.target, row.prediction]).all():
            raise ValueError(f"Non-finite target or prediction at {row.identifier}")
        seen[row.identifier] = row.split
        labels[row.identity].add(row.target)
        splits[row.identity].add(row.split)
        padded[row.identity.lstrip("A")].add(row.split)
    if not rows or not statistics_ids <= seen.keys():
        raise ValueError("Empty dataset or unknown preprocessing IDs")
    return {
        "counts": dict(Counter(seen.values())),
        "duplicate_rows": len(rows) - len({(r.identity, r.target, r.prediction) for r in rows}),
        "repeated_inputs": len(rows) - len(labels),
        "conflicting_inputs": sum(len(v) > 1 for v in labels.values()),
        "multi_split_inputs": sum(len(v) > 1 for v in splits.values()),
        "train_test_inputs": sum({"train", "test"} <= v for v in splits.values()),
        "train_test_padded_inputs": sum({"train", "test"} <= v for v in padded.values()),
        "normalization_rows_by_split": dict(Counter(seen[i] for i in statistics_ids)),
        "split_sha256": fingerprint(seen),
        "processed_sha256": fingerprint([(r.identifier, r.identity, r.target, r.prediction, r.split) for r in rows]),
    }


def aligned(pairs: list[tuple[str, float]], predictions: list[tuple[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    targets, estimates = dict(pairs), dict(predictions)
    if len(targets) != len(pairs) or len(estimates) != len(predictions):
        raise ValueError("Duplicate observation or prediction identifier")
    if not targets or not all(targets) or targets.keys() != estimates.keys():
        raise ValueError("Empty, missing or unexpected prediction IDs")
    return np.array(list(targets.values()), dtype=np.float64), np.array(
        [estimates[i] for i in targets], dtype=np.float64
    )


def score(target: np.ndarray, prediction: np.ndarray) -> dict:
    y, x = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.ndim != 1 or x.shape != y.shape or not len(y) or not np.isfinite([x, y]).all():
        raise ValueError("Expected matching nonempty finite vectors")
    # Override the task's zero-variance R2 fallback. Pearson also requires variation in x.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        values = SupervisedTask().epoch_metrics(x, y)
        varies = np.ptp(y) != 0
        return dict(
            n=len(y),
            pearson_r=float(np.corrcoef(x, y)[0, 1]) if varies and np.ptp(x) else None,
            mae=values["mae"],
            mse=values["mse"],
            rmse=float(np.sqrt(values["mse"])),
            r2=values["r2"] if varies else None,
        )

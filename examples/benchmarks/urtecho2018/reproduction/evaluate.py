"""Score archived predictions without training or checkpoint selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import RUN, digest, write_json


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    if y.ndim != 1 or y.shape != pred.shape or not y.size:
        raise ValueError("Expected aligned nonempty vectors")
    err = pred - y
    ss = np.sum((y - y.mean()) ** 2)
    r = float(np.corrcoef(y, pred)[0, 1]) if np.ptp(y) and np.ptp(pred) else None
    return dict(
        r2=float(1 - np.sum(err**2) / ss) if np.ptp(y) else None,
        pearson=r,
        pearson_squared=None if r is None else r * r,
        rmse=float(np.sqrt(np.mean(err**2))),
        mae=float(np.mean(np.abs(err))),
    )


def score(y: np.ndarray, pred: np.ndarray, scale: str) -> dict:
    if scale == "raw":
        return {"raw": metrics(y, pred)}
    if scale != "log10":
        raise ValueError(f"Unknown scale {scale}")
    return {"log10": metrics(np.log10(y), pred), "raw": metrics(y, 10.0**pred)}


def evaluate(output: Path) -> dict:
    report = json.loads((output / "fits.json").read_text())
    archive = output / "predictions.npz"
    if digest(archive.read_bytes()) != report["predictions_sha256"]:
        raise ValueError("Predictions do not match fit metadata")
    groups = {}
    with np.load(archive) as arrays:
        observed = arrays["observed"]
        for fit in report["fits"]:
            key, model = fit["key"], fit["model"]
            test = arrays[key + "_test"]
            fit["metrics"] = score(observed[test], arrays[key + "_" + model], fit["scale"])
            fit_metrics = fit["metrics"][fit["scale"]]
            if key == "primary":
                print(model, fit["scale"], fit_metrics)
            else:
                group = key.rsplit("_", 1)[0]
                groups.setdefault(group, []).append(fit_metrics["r2"])
    report["resampled_log10_r2"] = {}
    for group, values in groups.items():
        if None in values:
            raise ValueError(f"Undefined R² in {group}")
        stats = dict(mean=np.mean(values), median=np.median(values), sd=np.std(values, ddof=1), draws=len(values))
        report["resampled_log10_r2"][group] = stats
        print(group, stats["mean"], "+/-", stats["sd"])
    write_json(output / "metrics.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    evaluate(parser.parse_args().output)

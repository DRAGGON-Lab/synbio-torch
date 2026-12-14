"""Fit the frozen protocol and save held-out predictions for independent scoring."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..data import DATA, FILE, RUN, digest, parse, write_json
from .baselines import anova, least_squares, terms
from .models import fit_network


def train(directory: Path, output: Path, primary_only: bool = False, iterations: int = 300) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    blob = (directory / FILE).read_bytes()
    splits_path = directory / "splits.npz"
    if digest(blob) != manifest["sha256"] or digest(splits_path.read_bytes()) != manifest["splits_sha256"]:
        raise ValueError("Data or assignments changed since preparation")
    data = parse(blob)
    output.mkdir(exist_ok=True, parents=True)
    report = dict(
        sha256=manifest["sha256"],
        splits_sha256=manifest["splits_sha256"],
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        max_iterations=iterations,
        fits=[],
    )
    arrays = {"names": data.names, "observed": data.y}
    with np.load(splits_path) as splits:
        if not np.array_equal(splits["names"], data.names):
            raise ValueError("Assignments and variant identifiers disagree")
        for split in manifest["splits"]:
            key = split["key"]
            if primary_only and key != "primary":
                continue
            fit, test = splits[key + "_train"], splits[key + "_test"]
            arrays[key + "_test"] = test
            x, held_out = data.x[fit], data.x[test]
            for model in ("A", "B", "C", "D", "MLP") if key == "primary" else ("MLP",):
                start = perf_counter()
                scale = "raw" if model in ("A", "B") else "log10"
                y = data.y[fit] if scale == "raw" else np.log10(data.y[fit])
                if model == "MLP":
                    predictions, details = fit_network(x, y, held_out, split["seed"], iterations)
                else:
                    predictions, details = least_squares(x, y, held_out, model in ("B", "D"))
                seconds = perf_counter() - start
                if not np.isfinite(predictions).all():
                    raise ValueError(f"Nonfinite predictions for {model} {key}")
                if model == "D":
                    report["anova"] = anova(terms(x, True), y)
                arrays[key + "_" + model] = predictions
                report["fits"].append(
                    dict(
                        **split,
                        model=model,
                        scale=scale,
                        n_train=len(fit),
                        n_test=len(test),
                        seconds=seconds,
                        **details,
                    )
                )
            print(f"Finished {key}", flush=True)
    archive = output / "predictions.npz"
    np.savez_compressed(archive, **arrays)
    report["predictions_sha256"] = digest(archive.read_bytes())
    write_json(output / "fits.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.data, args.output, args.primary_only)

"""Score preselected groups on the pinned test partition or an explicitly marked fixture."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from synbiotorch.engine import select_device

from .data import Rows, dataset, write_json
from .probability import align, intervals, mixture, nll
from .train import CRITERION, build, environment, groups, predict

LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])


def point(y, pred):
    err = pred - y
    sst = np.sum((y - y.mean()) ** 2)
    return dict(
        r2=1 - np.sum(err**2) / sst if sst > 0 else None,
        mae=np.mean(np.abs(err)),
        rmse=np.sqrt(np.mean(err**2)),
        within_twofold=np.mean((pred >= y / 2) & (pred <= 2 * y)),
    )


def bootstrap(y, pred, draws):
    rng = np.random.default_rng(0)
    samples = [point(y[i], pred[i]) for i in (rng.integers(len(y), size=len(y)) for _ in range(draws))]
    result = {}
    for metric in ("r2", "mae", "rmse"):
        values = [item[metric] for item in samples if item[metric] is not None]
        result[metric] = np.quantile(values, [0.025, 0.975]).tolist() if values else None
    return result


def restore(path: Path, state: dict, group: str):
    selection = state["best"][group]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != selection["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = max(state["history"], key=lambda item: item["validation_r2"][group])
    indices = groups(len(state["members"]))[group]
    specs = [state["config"]["members"][i] for i in indices]
    if (
        checkpoint["fingerprint"] != state["dataset"]["fingerprint"]
        or checkpoint["selection"] != CRITERION
        or checkpoint["epoch"] != expected["epoch"]
        or checkpoint["epoch"] != selection["epoch"]
        or checkpoint["validation_r2"] != expected["validation_r2"][group]
        or selection["member_indices"] != indices
        or selection["validation_r2"] != checkpoint["validation_r2"]
        or [m["spec"] for m in checkpoint["members"]] != specs
    ):
        raise ValueError("Checkpoint metadata mismatch")
    return checkpoint["members"]


def evaluate_group(test: Rows, members: list, device: torch.device, output: Path, draws: int):
    results = []
    for member in members:
        model = build(member["spec"], device)
        model.load_state_dict(member["model_state"])
        results.append(predict(model, test, device, 512))
    params = align(test.ids, results)
    summary = {k: v.numpy() for k, v in mixture(params).items()}
    mean = summary["mean"]
    std = summary["std"]
    error = np.abs(test.y - mean)
    lower, upper, covered = intervals(params.numpy(), test.y, LEVELS)
    np.savez_compressed(
        output,
        ids=test.ids,
        observed=test.y,
        parameters=params.numpy(),
        **summary,
        levels=LEVELS,
        lower=lower,
        upper=upper,
        covered=covered,
    )
    return dict(
        n_test=len(test.y),
        members=len(members),
        predictions=output.name,
        **point(test.y, mean),
        ci95=bootstrap(test.y, mean, draws),
        clipped_nll=nll(params, torch.from_numpy(test.y)).item(),
        pearson_std_absolute_error=np.corrcoef(std, error)[0, 1] if np.ptp(std) and np.ptp(error) else None,
        calibration=[
            dict(nominal=p, coverage=c, mean_width=w)
            for p, c, w in zip(LEVELS, covered.mean(0), (upper - lower).mean(0), strict=True)
        ],
    )


def evaluate(directory: Path, device: torch.device):
    start = perf_counter()
    state = json.loads((directory / "run.json").read_text())
    mode = state["config"]["mode"]
    rows, meta = dataset(mode)
    if meta != state["dataset"]:
        raise ValueError("Run and evaluation datasets differ")
    draws = 2000 if mode == "reproduction" else 100
    report = dict(
        mode=mode,
        dataset=meta,
        config=state["config"],
        training_environment=state["environment"],
        training_seconds=state["runtime_seconds"],
        environment=environment(device),
        scipy=scipy.__version__,
        bootstrap_draws=draws,
        bootstrap_seed=0,
        selection=state["best"],
        members=state["members"],
        measured={},
    )
    if mode == "reproduction":
        metrics = Path(__file__).resolve().parents[1] / "results/metrics"
        published = json.loads((metrics / "published.json").read_text())["models"]
        report.update(
            published_reference=dict(
                source="SAPIENs data/sourcedata_folder/Fig4b.txt", single=published["ResNet"], ten=published["SAPIENs"]
            ),
            archived_reference=json.loads((metrics / "transformers.json").read_text())["runs"],
        )
    for group in groups(len(state["members"])):
        selected = state["best"][group]
        members = restore(directory / selected["checkpoint"], state, group)
        result = evaluate_group(rows["test"], members, device, directory / f"{group}_predictions.npz", draws)
        report["measured"][group] = result
        print(mode, group, "epoch", selected["epoch"], "R2", result["r2"], "MAE", result["mae"])
    report["runtime_seconds"] = perf_counter() - start
    write_json(directory / "metrics.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if json.loads((args.run / "run.json").read_text())["config"]["mode"] == "smoke":
        torch.set_num_threads(1)
        device = torch.device("cpu")
    else:
        device = torch.device(args.device) if args.device else select_device()
    evaluate(args.run, device)

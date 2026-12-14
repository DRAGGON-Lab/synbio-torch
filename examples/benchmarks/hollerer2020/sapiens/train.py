"""Fit the fixed benchmark, selecting one shared epoch per ensemble using validation R²."""

import argparse
import hashlib
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from synbiotorch.engine import select_device
from synbiotorch.reproducibility import set_seed

from .data import ROOT, RUN, Rows, dataset, write_json
from .model import CONFIGS, L2, SLOPE, ResNet
from .probability import EPS, moments, nll

SEEDS = (10, 20, 30, 40, 50)
CRITERION = "first maximum validation R2 of the group mean at a shared epoch"


def configuration(mode: str, count: int, architecture: int = 1) -> dict:
    if count not in (1, 5, 10) or architecture not in CONFIGS or (count == 10 and architecture != 1):
        raise ValueError("Choose 1 or 5 members of one config, or 10 starting at config 1")
    if mode not in ("smoke", "reproduction"):
        raise ValueError("Invalid mode")
    smoke = mode == "smoke"
    members = []
    for number in ([1, 2] if count == 10 else [architecture]):
        cfg = CONFIGS[number].copy()
        if smoke:
            cfg["channels"] = 8 * number
        for seed in SEEDS[:count]:
            members.append(dict(config=number, seed=seed, torch_seed=seed + 10, **cfg))
    return dict(
        mode=mode,
        members=members,
        batch_size=8 if smoke else 512,
        epochs=2 if smoke else 300,
        eval_every=1 if smoke else 5,
        selection=CRITERION,
        activation_slope=SLOPE,
        l2=L2,
        optimizer="Adam",
        betas=[0.9, 0.999],
        adam_epsilon=1e-7,
        likelihood_clip=EPS,
        precision="float32",
    )


def groups(count: int):
    result = {"one": [0]}
    if count >= 5:
        result["five"] = list(range(5))
    if count == 10:
        result.update(one_b=[5], five_b=list(range(5, 10)), ten=list(range(10)))
    return result


def build(spec: dict, device: torch.device):
    set_seed(spec["torch_seed"])
    return ResNet(spec["channels"], spec["kernel"]).to(device)


@torch.no_grad()
def predict(model, rows: Rows, device: torch.device, batch: int):
    model.eval()
    params = torch.cat([model(x.to(device)).cpu() for x in rows.x.split(batch)])
    if not torch.isfinite(params).all() or (params <= 0).any():
        raise ValueError("Invalid shape parameters")
    return rows.ids, params.numpy()


def validation_r2(y: np.ndarray, means: np.ndarray) -> float:
    total = np.sum((y - y.mean()) ** 2)
    if not total > 0:
        raise ValueError("Constant validation labels")
    return float(1 - np.sum((y - means.mean(axis=0)) ** 2) / total)


def save_checkpoint(
    directory: Path, group: str, indices: list, models: list, epoch: int, score: float, config: dict, meta: dict
):
    path = directory / f"{group}.pt"
    payload = dict(
        epoch=epoch,
        validation_r2=score,
        fingerprint=meta["fingerprint"],
        selection=CRITERION,
        members=[dict(spec=config["members"][i], model_state=models[i].state_dict()) for i in indices],
    )
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return dict(epoch=epoch, validation_r2=score, checkpoint=path.name, member_indices=indices)


def environment(device):
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).resolve().parents[1] / "prepare.py"]
    return dict(
        commit=git.stdout.strip() or None,
        source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        platform=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=str(device),
        threads=torch.get_num_threads(),
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
    )


def train(output: Path, config: dict, device: torch.device):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty run directory: {output}")
    rows, meta = dataset(config["mode"])
    training, val = rows["train"], rows["val"]
    del rows
    output.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    state = dict(config=config, dataset=meta, environment=environment(device), history=[], best={}, members=[])
    write_json(output / "config.resolved.json", state)
    models, optimizers, loaders = [], [], []
    tensors = TensorDataset(training.x, torch.from_numpy(training.y).float())
    for spec in config["members"]:
        model = build(spec, device)
        models.append(model)
        optimizers.append(
            torch.optim.Adam(
                model.parameters(), lr=spec["lr"], eps=config["adam_epsilon"], betas=tuple(config["betas"])
            )
        )
        loaders.append(
            DataLoader(
                tensors,
                batch_size=config["batch_size"],
                shuffle=True,
                generator=torch.Generator().manual_seed(spec["seed"]),
            )
        )
        state["members"].append(dict(**spec, parameters=sum(p.numel() for p in model.parameters()), seconds=0.0))
    for epoch in range(config["eval_every"], config["epochs"] + 1, config["eval_every"]):
        means = []
        for i, (model, optimizer, loader) in enumerate(zip(models, optimizers, loaders, strict=True)):
            before = perf_counter()
            model.train()
            for _ in range(config["eval_every"]):
                for x, y in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = nll(model(x.to(device)), y.to(device)) + model.penalty()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss for member {i} before epoch {epoch}")
                    loss.backward()
                    optimizer.step()
            _, params = predict(model, val, device, config["batch_size"])
            means.append(moments(torch.from_numpy(params).double())[0].numpy())
            state["members"][i]["seconds"] += perf_counter() - before
        scores = {}
        for group, indices in groups(len(models)).items():
            score = validation_r2(val.y, np.stack(means)[indices])
            scores[group] = score
            if group not in state["best"] or score > state["best"][group]["validation_r2"]:
                state["best"][group] = save_checkpoint(output, group, indices, models, epoch, score, config, meta)
        state["history"].append(dict(epoch=epoch, validation_r2=scores))
        print(epoch, scores, flush=True)
    for selected in state["best"].values():
        path = output / selected["checkpoint"]
        with path.open("rb") as handle:
            selected["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    state["runtime_seconds"] = perf_counter() - start
    write_json(output / "run.json", state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "reproduction"], default="smoke")
    parser.add_argument("--members", type=int, choices=[1, 5, 10], default=1)
    parser.add_argument("--architecture", type=int, choices=[1, 2], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "smoke":
        torch.set_num_threads(1)
        device = torch.device("cpu")
    else:
        device = torch.device(args.device) if args.device else select_device()
    config = configuration(args.mode, args.members, args.architecture)
    train(args.output or RUN / f"{args.mode}_{args.architecture}_{args.members}", config, device)

"""Measure CPU optimizer steps on continuous numeric tensors. No observations or checkpoints."""

from statistics import median
from time import perf_counter

import torch

from .data import RUN, TRAIN, write_json
from .model import CONFIGS, ResNet
from .probability import nll


def estimate():
    torch.set_num_threads(4)
    results = []
    for number, spec in CONFIGS.items():
        torch.manual_seed(42)
        model = ResNet(spec["channels"], spec["kernel"])
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["lr"], eps=1e-7)
        x = torch.randn(512, 4, 17)
        y = torch.linspace(0, 1, 512)
        samples = []
        for _ in range(4):
            start = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = nll(model(x), y) + model.penalty()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            samples.append(perf_counter() - start)
        results.append(
            dict(
                config=number,
                parameters=sum(p.numel() for p in model.parameters()),
                warmup_seconds=samples[0],
                step_seconds=samples[1:],
                estimated_member_hours=median(samples[1:]) * TRAIN / 512 * 300 / 3600,
            )
        )
    RUN.mkdir(parents=True, exist_ok=True)
    report = dict(
        batch_size=512,
        threads=4,
        torch=str(torch.__version__),
        samples=results,
        estimated_ten_hours=5 * sum(r["estimated_member_hours"] for r in results),
    )
    write_json(RUN / "estimate.json", report)
    print(report)


if __name__ == "__main__":
    estimate()

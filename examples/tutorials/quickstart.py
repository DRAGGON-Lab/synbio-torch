"""Quickstart: train a graph transformer on synthetic SBOL data.

Runs fully offline (the synthetic corpus source generates SBOL components in
memory) and finishes in seconds on CPU. Demonstrates the Python API:

    python examples/tutorials/quickstart.py
"""

from __future__ import annotations

import synbiotorch as sbt
from synbiotorch import config


def main() -> None:
    run = sbt.RunConfig(
        seed=0,
        output_dir="runs/quickstart",
        corpus=config.Corpus(source="synthetic", n=200, label_key="strength"),
        encoder=config.Encoder(kind="graph"),
        model=config.Model(
            hidden_size=32,
            arch=config.GraphArch(family="graph", num_hidden_layers=2, num_attention_heads=4),
        ),
        task=config.Task(kind="supervised", objective="regression"),
        train=config.Train(batch_size=16, epochs=40, lr=1.0e-3, amp=False),
    )
    metrics = sbt.run_training(run)
    print("final metrics:", metrics)


if __name__ == "__main__":
    main()

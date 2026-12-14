"""Quickstart: train a graph transformer on synthetic SBOL data.

Runs fully offline (the synthetic corpus source generates SBOL components in
memory) and finishes in seconds on CPU. Demonstrates the Python API:

    python examples/tutorials/quickstart.py
"""

from __future__ import annotations

from synbiotorch import RunConfig, run_training
from synbiotorch.config import CorpusConfig, EncoderConfig, GraphArch, ModelConfig, TaskConfig, TrainConfig


def main() -> None:
    config = RunConfig(
        seed=0,
        output_dir="runs/quickstart",
        corpus=CorpusConfig(source="synthetic", n=200, label_key="strength"),
        encoder=EncoderConfig(kind="graph"),
        model=ModelConfig(
            hidden_size=32,
            arch=GraphArch(family="graph", num_hidden_layers=2, num_attention_heads=4),
        ),
        task=TaskConfig(kind="supervised", objective="regression"),
        train=TrainConfig(batch_size=16, epochs=40, lr=1.0e-3, amp=False),
    )
    metrics = run_training(config)
    print("final metrics:", metrics)


if __name__ == "__main__":
    main()

"""Try both TITANS blocks and three memory modes on the same synthetic data."""

from itertools import product

import synbiotorch as sbt
from synbiotorch import config
from synbiotorch.models import titans


def build_config(variant: titans.Variant, memory_mode: config.MemoryMode) -> sbt.RunConfig:
    return sbt.RunConfig(
        seed=42,
        output_dir=f"runs/titans/{variant}/{memory_mode}",
        corpus=config.CorpusConfig(source="synthetic", n=16, synthetic_seed=7),
        tokenizer=config.TokenizerConfig(kind="nonoverlap_kmer", k=1),
        model=config.ModelConfig(
            hidden_size=8,
            arch=titans.Arch(variant=variant, num_layers=1, num_attention_heads=2, segment_length=8),
        ),
        task=config.TaskConfig(kind="causal"),
        # Keep two segments connected so MAC writes can affect the next segment's loss.
        stream=config.StreamConfig(memory_mode=memory_mode, gradient_horizon=2),
        train=config.TrainConfig(batch_size=2, max_steps=2, eval_every_n_steps=2, amp=False, precision="fp32"),
    )


def main() -> None:
    variants: tuple[titans.Variant, ...] = ("mac", "gated_mac")
    modes: tuple[config.MemoryMode, ...] = ("adaptive", "frozen", "none")
    for variant, mode in product(variants, modes):
        metrics = sbt.run_training(build_config(variant, mode))
        print(f"{variant} {mode} val_bits_per_base={metrics['val_bits_per_base']:.4f}")


if __name__ == "__main__":
    main()

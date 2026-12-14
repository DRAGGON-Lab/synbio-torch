"""Try both TITANS blocks and three memory modes on the same synthetic data."""

from itertools import product

from synbiotorch import RunConfig, run_training
from synbiotorch.config import (
    CorpusConfig,
    MemoryMode,
    ModelConfig,
    StreamConfig,
    TaskConfig,
    TitansArch,
    TitansVariant,
    TokenizerConfig,
    TrainConfig,
)


def build_config(variant: TitansVariant, memory_mode: MemoryMode) -> RunConfig:
    return RunConfig(
        seed=42,
        output_dir=f"runs/titans/{variant}/{memory_mode}",
        corpus=CorpusConfig(source="synthetic", n=16, synthetic_seed=7),
        tokenizer=TokenizerConfig(kind="nonoverlap_kmer", k=1),
        model=ModelConfig(
            hidden_size=8,
            arch=TitansArch(variant=variant, num_layers=1, num_attention_heads=2, segment_length=8),
        ),
        task=TaskConfig(kind="causal"),
        # Keep two segments connected so MAC writes can affect the next segment's loss.
        stream=StreamConfig(memory_mode=memory_mode, gradient_horizon=2),
        train=TrainConfig(batch_size=2, max_steps=2, eval_every_n_steps=2, amp=False, precision="fp32"),
    )


def main() -> None:
    variants: tuple[TitansVariant, ...] = ("mac", "gated_mac")
    modes: tuple[MemoryMode, ...] = ("adaptive", "frozen", "none")
    for variant, mode in product(variants, modes):
        metrics = run_training(build_config(variant, mode))
        print(f"{variant} {mode} val_bits_per_base={metrics['val_bits_per_base']:.4f}")


if __name__ == "__main__":
    main()

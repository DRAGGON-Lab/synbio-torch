from __future__ import annotations

from typing import get_type_hints

import pytest

import synbiotorch as sbt
from synbiotorch import config, models
from synbiotorch.config import RunConfig
from synbiotorch.exceptions import ConfigError
from synbiotorch.models import titans


def test_namespaced_constructors_preserve_existing_types():
    assert sbt.RunConfig is config.RunConfig
    for name in (
        "Corpus",
        "Tokenizer",
        "Encoder",
        "Split",
        "Packing",
        "Model",
        "Task",
        "Stream",
        "Train",
        "Distributed",
        "EarlyStop",
        "Wandb",
    ):
        assert getattr(config, name) is getattr(config, f"{name}Config")
    assert titans.Arch is config.TitansArch is config.TitansConfig
    assert titans.Variant is config.TitansVariant


def test_typed_titans_run_roundtrips_through_yaml(tmp_path):
    run = sbt.RunConfig(
        corpus=config.Corpus(source="synthetic"),
        tokenizer=config.Tokenizer(kind="nonoverlap_kmer"),
        model=config.Model(hidden_size=8, arch=titans.Arch(variant="gated_mac", segment_length=8)),
        task=config.Task(kind="causal"),
        stream=config.Stream(memory_mode="frozen"),
        train=config.Train(max_steps=2, amp=False, precision="fp32"),
    )
    path = tmp_path / "run.yaml"
    path.write_text(run.to_yaml())
    loaded = RunConfig.from_yaml(path)
    assert loaded == run
    assert isinstance(loaded.model.arch, titans.Arch)
    assert loaded.model.arch.variant == "gated_mac"
    assert loaded.stream.enabled and loaded.stream.memory_mode == "frozen"


def test_model_exports_remain_discoverable_and_typed():
    assert set(models.__all__).issubset(dir(models))
    for name in models.__all__:
        assert hasattr(models, name)
    assert get_type_hints(models.build_model)["model_config"] is config.Model
    assert get_type_hints(models.build_architecture)["model_config"] is config.Model
    assert get_type_hints(titans.TitansCausalLM.__init__)["config"] is titans.Arch


def test_fasta_config_roundtrip(tmp_path):
    yaml_text = """
seed: 7
output_dir: runs/test
corpus:
  source: fasta
  path: data/seqs.fasta
  label_key: measure
tokenizer:
  kind: kmer
  k: 4
task:
  kind: supervised
  objective: regression
"""
    path = tmp_path / "run.yaml"
    path.write_text(yaml_text)
    config = RunConfig.from_yaml(path)
    assert config.seed == 7
    assert config.corpus.source == "fasta"
    assert config.tokenizer.k == 4
    # Round-trips through YAML serialization.
    assert "seed: 7" in config.to_yaml()


def test_sbol_db_requires_base_url():
    with pytest.raises(ConfigError):
        RunConfig.model_validate({"corpus": {"source": "sbol_db"}})


def test_classification_requires_num_classes():
    with pytest.raises(ConfigError):
        RunConfig.model_validate(
            {
                "corpus": {"source": "fasta", "path": "x.fasta"},
                "task": {"kind": "supervised", "objective": "classification"},
            }
        )


def test_split_ratios_must_sum_to_one():
    with pytest.raises(ConfigError):
        RunConfig.model_validate(
            {
                "corpus": {"source": "fasta", "path": "x.fasta"},
                "splits": {"ratios": [0.5, 0.4, 0.4]},
            }
        )

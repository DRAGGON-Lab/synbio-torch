"""Check the public example paths without fetching data or constructing models."""

import json
from pathlib import Path

import numpy as np
import pytest

from synbiotorch.config import RunConfig

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_tutorials() -> None:
    configs = EXAMPLES / "tutorials/configs"
    assert (configs / "train_graph.yaml").is_file()
    for path in configs.glob("*.yaml"):
        corpus = RunConfig.from_yaml(path).corpus
        if str(getattr(corpus, "path", "")).startswith("examples/"):
            assert (ROOT / corpus.path).is_file()


@pytest.mark.parametrize(
    "paper,experiment,count",
    [("kosuri2013", "encoders", 6), ("hollerer2020", "transformers", 3), ("urtecho2020", "models", 9)],
)
def test_archived_experiments(paper: str, experiment: str, count: int) -> None:
    base = EXAMPLES / "benchmarks" / paper
    report = base / "results/metrics" / f"{experiment}.json"
    runs = json.loads(report.read_text())["runs"]
    if isinstance(runs, dict):
        runs = [row for group in runs.values() for row in group if row["run"]]
    assert len(runs) == count
    for row in runs:
        name = row["run"]
        config = RunConfig.from_yaml(base / experiment / "configs" / f"{name}.yaml")
        assert Path(config.output_dir).name == name
        archive = base / "results/predictions" / experiment / f"{name}.npz"
        if "predictions" in row:
            assert ROOT / row["predictions"] == archive
        with np.load(archive, allow_pickle=False) as data:
            assert data["y_true"].shape == data["y_pred"].shape == (row["n_test"],)


def test_hollerer_comparison(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    from examples.benchmarks.hollerer2020 import compare

    rows, audit = compare.compare()
    archived = json.loads((compare.BASE / "results/comparison.json").read_text())
    assert len(rows) == len(archived) == 14
    for row, reference in zip(rows, archived, strict=True):
        assert row == pytest.approx(reference)
    assert set(audit["groups"]) == set(compare.GROUPS)
    assert audit["paper_mean_abs_gap_pp"] == compare.read(compare.METRICS / "calibration.json")["paper_mean_abs_gap_pp"]

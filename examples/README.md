# SynBio-Torch examples

Run commands from the repository root after `uv sync --locked --extra dev`.

- [Tutorials](tutorials/README.md) cover the offline quickstart, configuration files, bundled fixtures and experiment tracking.
- [Benchmarks](benchmarks/README.md) collect published datasets, experiments and archived results by paper.
- [Shared utilities](shared/README.md) support more than one example.

## Moving an existing workflow

The following paths are relative to `examples/`. Keep existing dataset caches under repository-level `data/`
and training outputs under `runs/`. Saved checkpoint and run names are unchanged.

| Previous location | Current location |
|---|---|
| `quickstart.py`, `run_wandb_examples.py`, demo `data/` and general `configs/` | `tutorials/` |
| `prepare_dnabert2.py` | `shared/prepare_dnabert2.py` |
| `prepare_hollerer_rbs.py`, `prepare_kosuri.py`, `prepare_urtecho_promoters.py` | `benchmarks/<paper>/prepare.py` |
| `eval_<name>.py` | `benchmarks/<paper>/<experiment>/evaluate.py` |
| `configs/<name>_*.yaml` | `benchmarks/<paper>/<experiment>/configs/` with the same filenames |
| `<name>_test_metrics.json` | `benchmarks/<paper>/results/metrics/<experiment>.json` |
| `<name>_predictions/*.npz` | `benchmarks/<paper>/results/predictions/<experiment>/` with the same filenames |

Use the benchmark catalogue to find each paper and experiment. Update any external paths, including
`examples/data/` references in saved tutorial configs, to the locations above.

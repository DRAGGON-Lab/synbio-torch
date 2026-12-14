# Scientific benchmarks

Run each linked guide from the repository root. Scores use different targets and partitions across papers.

| Paper | Experiment | Scope |
|---|---|---|
| [Kosuri 2013](kosuri2013/README.md) | `encoders` | Sequence, structure and graph comparisons on two splits |
| [Urtecho 2018](urtecho2018/README.md) | `reproduction`, `ensemble`, `replicate_validation` | Reporter library, paired splits and replicate holdouts |
| [Höllerer 2020](hollerer2020/README.md) | `transformers`, `sapiens` | Historical models, SAPIENs reproduction and uncertainty on the same test set |
| [Urtecho 2020](urtecho2020/README.md) | `models` | Genome-wide promoter classification and regression |

## Adding a paper

1. Use an `authorYYYY/` directory with a guide identifying the DOI, data source, licence, target,
   splits and evaluation scale. Include the commands to reproduce the study and its known limitations.
2. Keep paper-wide preparation in `prepare.py`. Place each experiment and any YAML configs in a
   descriptive subdirectory. Put a helper in [shared](../shared/README.md) only when multiple papers use it.
3. Record data versions, hashes and transformations. Identify reported values, archived baselines and
   independently measured results separately. Mark unavailable measurements explicitly.
4. Put aggregate snapshots in `results/metrics/` and any comparison summary or figures under `results/`.
   Only archive permitted predictions under `results/predictions/<experiment>/`.
   Keep restricted row-level files, live runs, downloads and checkpoints out of version control.
5. Add offline tests. Check config paths, archived IDs or row counts, and links after any move.

The three original evaluators write to the tracked snapshot locations by default. Use
`--metrics-out runs/<run>/metrics.json` to keep a new evaluation separate from the archive.

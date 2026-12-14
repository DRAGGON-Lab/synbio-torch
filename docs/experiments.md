# Experiments

An experiment combines a valid `RunConfig` with the fields to vary. The
[bundled example](../examples/tutorials/experiments/titans_methodological_inquiry.yaml)
uses two TITANS block variants, three memory modes and two seeds for 12 runs. Each
run takes two optimizer steps on synthetic fixtures. Use it to check the
comparisons before interpreting any performance differences.

## Preview and select runs

Run from the repository root. The preview resolves the YAML without training.

```bash
spec=examples/tutorials/experiments/titans_methodological_inquiry.yaml
synbiotorch experiment show "$spec" --summary
synbiotorch experiment run "$spec" --where variant=gated_mac --where seed=42
```

The second command runs three memory conditions. Filters match variable names
from the experiment, and every filter must match. Use `--run-id` for individual
IDs. Selecting a subset preserves the run IDs and output directories of the full
experiment. For the complete resolved configs and pairings, use
`synbiotorch experiment show "$spec" --output runs.json`.

```python
from synbiotorch import Experiment

experiment = Experiment.from_yaml("examples/tutorials/experiments/titans_methodological_inquiry.yaml")
runs = experiment.resolve()
for run in runs.select(where={"variant": "mac", "seed": 42}):
    print(run.run_id, run.values)
```

`runs.execute(where={"variant": "mac", "seed": 42})` executes those three runs.
`runs.execute()` runs the full Cartesian product. Each output directory contains
`run.json` and `result.json` alongside the resolved config, metrics and checkpoints.

## Varying a setting

Each variable names a scalar field in the resolved configuration. For example,
add this entry to the `variables` list to compare two segment lengths.

```yaml
- name: width
  path: model.arch.segment_length
  values: [8, 16]
```

Changing segment length also changes the number of tokens in a fixed number
of steps. Check token budgets before comparing runs across widths.

## Contrasts

Contrasts name the values that differ. All other variables are matched
automatically, so this comparison pairs adaptive and frozen memory at the same
variant and seed.

```yaml
contrasts:
  - name: adaptive_vs_frozen
    treatment: {memory_condition: adaptive}
    control: {memory_condition: frozen}
    metric: val_bits_per_base
    direction: lower
```

The resolved contrast contains explicit treatment/control run IDs.

## Qualification

Most experiments need no qualification section. To vary execution machinery,
put its reference value in `reference`. Other values must have evidence covering
the experiment's invariants:

```yaml
variables:
  - name: precision
    path: train.precision
    values: [fp32, bf16]

reference:
  precision: fp32

invariants:
  - stream_ownership
  - higher_order_autograd

qualifications:
  - when: {precision: bf16}
    invariants: [stream_ownership, higher_order_autograd]
    evidence: [artifacts/bf16-qualification.json]
```

Qualification does not bypass `RunConfig` validation. Unsupported combinations
still fail before they can run.

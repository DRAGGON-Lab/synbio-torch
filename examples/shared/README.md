# Shared example utilities

[prepare_dnabert2.py](prepare_dnabert2.py) prepares the local DNABERT-2 copy for the Höllerer and
Urtecho 2020 benchmarks. Run from the repository root with network access when needed.

```sh
uv run --with huggingface_hub python examples/shared/prepare_dnabert2.py
```

The destination remains `data/dnabert2/`. Existing local copies can be reused.

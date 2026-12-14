"""Cache the original file and freeze splits before fitting any models."""

import argparse
import io
import math
import warnings
from pathlib import Path

import httpx
import numpy as np

from .data import DATA, EXPECTED_SHA256, FILE, LEVELS, URL, digest, parse, write_json

PERCENTAGES = (5, *range(10, 100, 10))


def partitions(n: int, seed: int):
    # Match make_split's default_rng shuffle and nearest-integer rounding.
    # Keep the initial test half completely outside the Methods resamples.
    def split(pool, key, percent, draw_seed):
        order = np.random.default_rng(draw_seed).permutation(pool)
        count = round(len(pool) * percent / 100)
        if not 0 < count < len(pool):
            raise ValueError("Too few observations for nonempty partitions")
        return dict(key=key, percent=percent, seed=draw_seed), order[:count], order[count:]

    full = np.arange(n)
    primary = split(full, "primary", 50, seed)
    yield primary
    for scope, pool in [("training", primary[1]), ("full", full)]:
        for percent in PERCENTAGES:
            for repeat in range(10):
                seed += 1
                yield split(pool, f"{scope}_{percent}_{repeat}", percent, seed)


def prepare(directory: Path, local: Path | None, seed: int) -> dict:
    cache = directory / FILE
    if local is not None or cache.exists():
        blob = (local or cache).read_bytes()
    else:
        response = httpx.get(URL, follow_redirects=True, timeout=60)
        response.raise_for_status()
        blob = response.content
    data = parse(blob)
    n = len(data.y)
    if digest(blob) != EXPECTED_SHA256 or n != 10898:
        warnings.warn(f"Source differs from verified GEO archive: SHA256 {digest(blob)}, {n} measured (expected 10898)")
    manifest = dict(
        url=URL,
        sha256=digest(blob),
        verified_sha256=EXPECTED_SHA256,
        measured=n,
        reported=10898,
        missing_targets=data.missing,
        controls_identified=0,
        unmeasured_combinations=math.prod(map(len, LEVELS.values())) - n,
        expression_range=[data.y.min(), data.y.max()],
        levels_reference_first=LEVELS,
        splits=[],
    )
    arrays = {"names": data.names}
    for meta, train, test in partitions(n, seed):
        manifest["splits"].append(meta)
        arrays[meta["key"] + "_train"] = train
        arrays[meta["key"] + "_test"] = test
    archive = io.BytesIO()
    np.savez_compressed(archive, **arrays)
    manifest["splits_sha256"] = digest(archive.getvalue())
    directory.mkdir(parents=True, exist_ok=True)
    if not cache.exists() or cache.read_bytes() != blob:
        cache.write_bytes(blob)
    (directory / "splits.npz").write_bytes(archive.getvalue())
    write_json(directory / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Local copy of " + FILE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    info = prepare(args.data, args.local, args.seed)
    print(f"{info['measured']} measured, {info['unmeasured_combinations']} unmeasured, SHA256 {info['sha256']}")

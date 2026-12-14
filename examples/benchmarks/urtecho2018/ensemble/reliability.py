"""Audit replicate agreement without changing the Phase 1 targets or fitting any model."""

import argparse
import gzip
from pathlib import Path

import httpx
import numpy as np

from ..data import DATA, EXPECTED_SHA256, FILE, RUN, URL, digest, parse, write_json
from ..reproduction.evaluate import metrics

MAPPING = "GSE108535_barcode_mapping.txt.gz"
COUNTS = "GSE108535_barcode_counts_normalized.txt.gz"
HASHES = {
    MAPPING: "b1d82403972a089dd571040563621d7c5317af5bac565668f8e9480ea6ee6e73",
    COUNTS: "8a613a4c71df1db89f2107ae8a1489a173c88498a23b3f694377b80926b51ae2",
}
SAMPLES = ("DNA_rep1.1", "DNA_rep1.2", "RNA_rep1.1", "RNA_rep1.2", "DNA_rep2", "RNA_rep2", "DNA_rep3", "RNA_rep3")


def source(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.exists():
        response = httpx.get(URL.replace(FILE, name), follow_redirects=True, timeout=120)
        response.raise_for_status()
        if digest(response.content) != HASHES[name]:
            raise ValueError(f"Unexpected download checksum for {name}")
        path.write_bytes(response.content)
    if digest(path.read_bytes()) != HASHES[name]:
        raise ValueError(f"Unexpected cached checksum for {name}")
    return path


def canonical(name: str) -> str:
    for prefix in ("gourse_136fold_up", "gourse_326fold_up"):
        if name.startswith(prefix + "_"):
            return prefix.replace("_", "-") + name[len(prefix) :]
    return name


def aggregate(names: np.ndarray, mapping: Path, counts: Path):
    indices = {name: i for i, name in enumerate(names)}
    lookup = {}
    with gzip.open(mapping, "rt") as rows:
        if next(rows).split() != ["barcode", "most_common", "name"]:
            raise ValueError("Unexpected mapping schema")
        for row in rows:
            key, _, name = row.split()
            idx = indices.get(canonical(name))
            if idx is not None:
                if key in lookup:
                    raise ValueError("Duplicate mapped key")
                lookup[key] = idx
    sums = np.zeros((len(names), 8))
    seen = set()
    with gzip.open(counts, "rt") as rows:
        if next(rows).split() != ["barcode", *["rLP5_min_" + s for s in SAMPLES]]:
            raise ValueError("Unexpected counts schema")
        for row in rows:
            key, *values = row.split()
            if key in lookup:
                if key in seen or len(values) != 8:
                    raise ValueError("Duplicate or malformed count record")
                seen.add(key)
                sums[lookup[key]] += [0 if v == "NA" else float(v) for v in values]
    denominators = sums[:, [0, 1, 4, 6]]
    if not np.isfinite(sums).all() or np.any(sums < 0) or np.any(denominators == 0):
        raise ValueError("Invalid replicate totals")
    return sums[:, [2, 3, 5, 7]] / denominators, dict(mapped_keys=len(lookup), matched_keys=len(seen))


def agreement(y: np.ndarray, replicates: np.ndarray) -> dict:
    # Average technical measurements in raw space before comparing biological replicates.
    bio = np.column_stack([replicates[:, :2].mean(axis=1), replicates[:, 2:]])
    positive = (replicates > 0).all(axis=1)
    error = np.abs(bio.mean(axis=1) - y)
    pairs = {"technical_1a_1b": replicates[:, :2]}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        pairs[f"biological_{i+1}_{j+1}"] = bio[:, [i, j]]
    report = dict(
        measured=len(y),
        positive_all_replicates=int(positive.sum()),
        zero_counts_by_replicate=(replicates == 0).sum(axis=0).tolist(),
        matched=int(np.isclose(bio.mean(axis=1), y, rtol=1e-9, atol=1e-12).sum()),
        max_absolute_error=error.max(),
        median_absolute_error=np.median(error),
        agreement={},
    )
    for name, pair in pairs.items():
        report["agreement"][name] = {}
        for scale, values in [("raw", pair), ("log10", np.log10(pair[positive]))]:
            scores = metrics(*values.T)
            report["agreement"][name][scale] = {
                key: scores[key] for key in ("pearson", "pearson_squared", "rmse", "mae")
            }
    report["median_within_variant_log10_sd"] = np.median(np.std(np.log10(bio[positive]), axis=1, ddof=1))
    return report


def audit(directory: Path, output: Path) -> None:
    blob = (directory / FILE).read_bytes()
    if digest(blob) != EXPECTED_SHA256:
        raise ValueError("Expected verified GEO variant file")
    data = parse(blob)
    replicates, counts = aggregate(data.names, source(directory, MAPPING), source(directory, COUNTS))
    report = agreement(data.y, replicates)
    report.update(
        counts,
        sha256={FILE: EXPECTED_SHA256, **HASHES},
        urls=[URL.replace(FILE, name) for name in (FILE, MAPPING, COUNTS)],
    )
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "reliability.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RUN / "phase2")
    args = parser.parse_args()
    audit(args.data, args.output)

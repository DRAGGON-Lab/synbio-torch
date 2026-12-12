"""Verified GEO schema and fixed categorical encoding from supplemental Figure S6."""

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path("data/urtecho2018")
RUN = Path("runs/urtecho2018")
FILE = "GSE108535_sigma70_variant_data.txt.gz"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE108nnn/GSE108535/suppl/" + FILE
EXPECTED_SHA256 = "f052b1e9983c13044848cba4c958667fe2c7f55f855e12f89216719bc74f7254"
# First value is missing from S6, subsequent values are I1-I30 in order.
LEVELS = {
    "UP_element": ("noUP", "gourse-136fold-up", "gourse-326fold-up"),
    "Minus35": (
        "35T->C/33G->C/31C->G",
        "35T->C/33G->T/31G->C",
        "35T->A/33G->T",
        "33G->A/31C->G",
        "34G->T/30A->C",
        "34G->T",
        "32A->C/31C->A",
        "consensus35",
    ),
    "Spacer": (
        "ECK125137640",
        "ECK125137108",
        "ECK125137104",
        "ECK125137405",
        "lac-spacer-17bp",
        "ECK125136938",
        "P1-6-17bp",
        "ECK125137726",
    ),
    "Minus10": (
        "consensus10",
        "12T->G",
        "12T->A",
        "7T->A",
        "9A->G/8A->T",
        "12T->G/7T->C",
        "12T->G/11A->T/9A->G/8A->T/7T->A",
        "12T->G/11A->T/7T->A",
    ),
    "Background": (
        "bg4427287:4427437",
        "bg991964:992114",
        "bg463205:463355",
        "bg1163421:1163571",
        "bg3514590:3514740",
        "bg4471352:4471502",
        "bg977040:977190",
        "bg4323949:4324099",
    ),
}
HEADER = ["name", *LEVELS, "RNA_exp_average"]


@dataclass
class Dataset:
    names: np.ndarray
    x: np.ndarray
    y: np.ndarray
    missing: list[str]


def parse(blob: bytes) -> Dataset:
    lines = gzip.decompress(blob).decode("utf-8").splitlines()
    if not lines or lines[0].split() != HEADER:
        raise ValueError(f"Expected GEO header {HEADER}")
    seen = set()
    missing = []
    names, factors, targets = [], [], []
    for number, line in enumerate(lines[1:], 2):
        fields = line.split()
        if len(fields) != len(HEADER):
            raise ValueError(f"Line {number}: expected seven fields")
        name, *values, target = fields
        for (key, levels), value in zip(LEVELS.items(), values, strict=True):
            if value not in levels:
                raise ValueError(f"Line {number}: unknown {key} {value!r} (possible control or schema change)")
        if name != "_".join(values):
            raise ValueError(f"Line {number}: identifier inconsistent with factors")
        if name in seen:
            raise ValueError(f"Line {number}: duplicate variant {name}")
        seen.add(name)
        if target == "NA":
            missing.append(name)
            continue
        y = float(target)
        if not np.isfinite(y) or y <= 0:
            raise ValueError(f"Line {number}: expected finite positive expression")
        names.append(name)
        factors.append(values)
        targets.append(y)
    if not names:
        raise ValueError("No measured variants")
    columns = np.asarray(factors).T
    blocks = [column[:, None] == levels[1:] for column, levels in zip(columns, LEVELS.values(), strict=True)]
    return Dataset(np.array(names), np.hstack(blocks).astype(float), np.array(targets), missing)


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

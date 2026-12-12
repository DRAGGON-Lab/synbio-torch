"""Recover published aggregates and rescore only actual paired observations."""

import csv
import io
import math
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .data import aligned, integrity, read_records, score
from .provenance import METRICS, ORDER, SUMMARY, SUPPLEMENT, Manifest


def table(raw: bytes, *, detailed: bool = False) -> dict:
    fields = (
        ("architecture", "train_dataset", "test_dataset", "n_samples", "pearson_r", "mae", "mse")
        if detailed
        else ("Architecture", "Train Dataset", "Test Dataset", "N", "Pearson r", "MAE", "MSE")
    )
    values = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        model, train, test, count, r, mae, mse = (row[k] for k in fields)
        key = model, train, test
        if key in values or not all(key):
            raise ValueError(f"Duplicate or missing result key {key}")
        metrics = dict(n=int(count), pearson_r=float(r), mae=float(mae), mse=float(mse))
        if (
            not all(map(math.isfinite, metrics.values()))
            or abs(metrics["pearson_r"]) > 1
            or min(metrics["mae"], metrics["mse"]) < 0
            or metrics["n"] < 1
        ):
            raise ValueError(f"Invalid aggregate for {key}")
        values[key] = metrics
    return values


def difference(value: float | None, reference: float) -> dict:
    if value is None:
        return {"absolute": None, "relative": None}
    delta = abs(reference - value)
    return {"absolute": delta, "relative": delta / abs(reference) if reference else None}


def evaluate(archive: Path, supplement: Path, m: Manifest) -> tuple[dict, dict]:
    release = m.archives["PromoterAtlas_paper"]
    release.check_file(archive)
    published = table(m.publication[SUPPLEMENT].verify(supplement.read_bytes(), SUPPLEMENT))
    rng = np.random.RandomState(42)
    audits, measurements, assignments, identities = {}, {}, {}, {}
    with ZipFile(archive) as z:
        recovered = table(release.member(z, METRICS, m.analysis[METRICS]), detailed=True)
        summary = table(release.member(z, SUMMARY, m.analysis[SUMMARY]))
        if published.keys() != summary.keys() or published.keys() != recovered.keys():
            raise ValueError("Supplement and archive table keys disagree")
        for key in ORDER:
            data = m.datasets[key]
            raw = release.member(z, data.member, data)
            rows = read_records(raw, key, data.rows, rng)
            # Audit the archived prefix without using these statistics in scoring.
            prefix = rows[: int(0.8 * len(rows))]
            audit = integrity(rows, {r.identifier for r in prefix})
            audits[data.display] = dict(audit, paper_n=data.paper_n, csv_n=data.rows)
            assignments[key] = {r.identifier: r.split for r in rows}
            identities[key] = {r.identity for r in rows}, {r.identity.lstrip("A") for r in rows}
            test = [r for r in rows if r.split == "test"]
            y, x = aligned([(r.identifier, r.target) for r in test], [(r.identifier, -r.prediction) for r in test])
            measurements[data.display] = dict(
                score(y, x), source=data.member, sha256=data.sha256, replay_split_sha256=audit["split_sha256"]
            )

    overlap = {}
    for a, b in combinations(ORDER, 2):
        overlap[f"{a}/{b}"] = dict(
            raw=len(identities[a][0] & identities[b][0]), padded=len(identities[a][1] & identities[b][1])
        )
    results = []
    for (model, train, test), paper in published.items():
        upstream = recovered[model, train, test]
        measured = measurements[test] if model == "PromCalc" else None
        if (
            summary[model, train, test]["n"] != paper["n"]
            or upstream["n"] != paper["n"]
            or (test in measurements and measurements[test]["n"] != paper["n"])
        ):
            raise ValueError(f"Test size discrepancy for {test}")
        results.append(
            dict(
                benchmark="protein" if model == "translation" else "transcription",
                model=model,
                train=train,
                test=test,
                paper=paper,
                archive=upstream,
                independent=measured,
                archive_summary_differences={k: v for k, v in summary[model, train, test].items() if v != paper[k]},
                status="replayed_baseline" if measured else "individual_predictions_unavailable",
                archive_vs_paper_r=difference(upstream["pearson_r"], paper["pearson_r"]),
                independent_vs_paper_r=difference(measured["pearson_r"] if measured else None, paper["pearson_r"]),
                independent_vs_archive_r=difference(measured["pearson_r"] if measured else None, upstream["pearson_r"]),
            )
        )
    return (
        dict(
            doi=m.doi,
            release_commit=release.commit,
            archive_sha256=release.sha256,
            sources={
                "paper": dict(file=SUPPLEMENT, sha256=m.publication[SUPPLEMENT].sha256),
                "archive": dict(file=METRICS, sha256=m.analysis[METRICS].sha256),
            },
            split="inferred from archived script, RandomState(42), no published ID lists",
            normalization="prefix exposure diagnostic only. No fitting or transforms of measured labels.",
            independent_scale="negative promcalc_Tx vs observed_logTxTxref, float64",
            datasets=audits,
            cross_dataset_overlap=overlap,
            results=results,
        ),
        assignments,
    )

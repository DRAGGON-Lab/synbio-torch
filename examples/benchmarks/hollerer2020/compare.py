"""Compare frozen reports, or audit all five groups in a completed run without refitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
METRICS = BASE / "results/metrics"
GROUPS = {"one": "Single A", "one_b": "Single B", "five": "Five A", "five_b": "Five B", "ten": "Ten combined"}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def gap(curve: list[dict]) -> float:
    """Unweighted mean absolute coverage gap, in percentage points, over Fig. 4f's nine nontrivial levels."""
    levels = {row["nominal"]: row["coverage"] for row in curve}
    if len(levels) != len(curve):
        raise ValueError("Duplicate coverage level")
    return 100 * float(np.mean([abs(levels[i / 10] - i / 10) for i in range(1, 10)]))


def audit_group(path: Path, row: dict, reference: np.ndarray) -> dict:
    """Check original IDs and labels and recompute central coverage from the full mixture."""
    from scipy.special import betainc

    with np.load(path, allow_pickle=False) as archive:
        ids, y, params = archive["ids"], archive["observed"], archive["parameters"]
        if ids.tolist() != [f"rbs_test_{i}" for i in range(len(reference))] or not np.array_equal(reference, y):
            raise ValueError(f"Test alignment mismatch in {path.name}")
        if params.shape != (row["members"], len(y), 2) or not np.isfinite(params).all() or (params <= 0).any():
            raise ValueError(f"Invalid mixture in {path.name}")
        a, b = params.transpose(2, 0, 1)
        means = a / (a + b)
        pred = means.mean(0)
        within = (means * (1 - means) / (a + b + 1)).mean(0)
        between = means.var(axis=0)
        np.testing.assert_allclose(archive["within"], within)
        np.testing.assert_allclose(archive["between"], between, atol=1e-15)
        np.testing.assert_allclose(archive["total"], within + between)
        np.testing.assert_allclose(pred, archive["mean"])
        mse = np.mean((pred - y) ** 2)
        np.testing.assert_allclose(
            [1 - mse / np.var(y), np.abs(pred - y).mean(), np.sqrt(mse)], [row[k] for k in ("r2", "mae", "rmse")]
        )
        levels = archive["levels"]
        tail = (1 - levels) / 2
        probability = betainc(a, b, y).mean(0)[:, None]
        hits = (tail <= probability) & (probability <= 1 - tail)
        np.testing.assert_array_equal(hits, archive["covered"])
        np.testing.assert_allclose(
            np.column_stack((levels, hits.mean(0), (archive["upper"] - archive["lower"]).mean(0))),
            [[c["nominal"], c["coverage"], c["mean_width"]] for c in row["calibration"]],
        )
        interior = (y > 0) & (y < 1)
        return {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mean_abs_gap_pp": gap(row["calibration"]),
            "interior_n": int(interior.sum()),
            "interior_coverage": {
                str(level): float(value) for level, value in zip(levels, hits[interior].mean(0), strict=True)
            },
            "mean_within_variance": float(archive["within"].mean()),
            "mean_between_variance": float(archive["between"].mean()),
        }


def compare(run: Path | None = None) -> tuple[list[dict], dict]:
    source = read(METRICS / "published.json")
    report = read(run / "metrics.json" if run else METRICS / "sapiens.json")
    manifest = read(BASE / "provenance.json")
    if report["mode"] != "reproduction" or report["dataset"] != manifest or report["measured"].keys() != GROUPS.keys():
        raise ValueError("Expected a complete ten-member reproduction on the verified split")
    n = manifest["counts"]["test"]["n"]
    rows = []

    def append(origin: str, label: str, stats: dict) -> None:
        rows.append(dict(source=origin, model=label, n_test=n, **{k: stats[k] for k in ("r2", "mae", "rmse")}))

    for label, published in source["models"].items():
        append("paper", label, published)

    # Transformer archives store float32 labels. Match all three in order before comparing.
    reference = None
    for entry in read(METRICS / "transformers.json")["runs"]:
        with np.load(BASE.parents[2] / entry["predictions"], allow_pickle=False) as archive:
            y, pred = archive["y_true"], archive["y_pred"]
            if reference is None:
                reference = y
            if y.shape != (n,) or pred.shape != y.shape or not np.array_equal(reference, y):
                raise ValueError("Transformer test rows differ")
            rmse = np.sqrt(np.mean((y.astype(float) - pred) ** 2))
            np.testing.assert_allclose(
                [1 - rmse**2 / np.var(y.astype(float)), np.mean(np.abs(pred.astype(float) - y))],
                [entry["test_r2"], entry["test_mae"]],
                atol=1e-7,
            )
            append("archive", entry["configuration"], dict(r2=entry["test_r2"], mae=entry["test_mae"], rmse=rmse))

    if run:
        with np.load(run / report["measured"]["ten"]["predictions"], allow_pickle=False) as archive:
            labels = archive["observed"]
        np.testing.assert_array_equal(labels.astype(reference.dtype), reference)
        labels_hash = hashlib.sha256(labels.tobytes()).hexdigest()
        if labels_hash != read(METRICS / "sapiens.json")["labels_sha256"]:
            raise ValueError("Unverified test observations")
        audit = dict(labels_sha256=labels_hash, groups={})
    else:
        audit = read(METRICS / "calibration.json")
    for key, label in GROUPS.items():
        row = report["measured"][key]
        if row["n_test"] != n:
            raise ValueError("Unexpected test size")
        if run:
            audit["groups"][key] = audit_group(run / row["predictions"], row, labels)
        append("reproduction", label, row)
    audit["paper_mean_abs_gap_pp"] = gap(source["coverage"])
    return rows, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed ten-member directory with metrics and prediction files")
    parser.add_argument("--output", type=Path, help="Directory for aggregate JSON copies")
    args = parser.parse_args()
    rows, audit = compare(args.run)
    print(f"{'Source':14} {'Model':30} {'R2':>10} {'MAE':>10} {'RMSE':>10}")
    for row in rows:
        print("{source:14} {model:30} {r2:10.6f} {mae:10.6f} {rmse:10.6f}".format(**row))
    print("\nMean absolute coverage gap (percentage points, 10% through 90%)")
    print(f"Paper SAPIENs      {audit['paper_mean_abs_gap_pp']:.2f}")
    for key, label in GROUPS.items():
        print(f"{label:18} {audit['groups'][key]['mean_abs_gap_pp']:.2f}")
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        for filename, value in [("comparison.json", rows), ("calibration.json", audit)]:
            (args.output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

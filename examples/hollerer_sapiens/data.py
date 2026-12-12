"""Read only the pinned ML-ready arrays. The historical CSV split remains untouched."""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from examples import prepare_hollerer_rbs as original

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "hollerer_sapiens"
SPLIT_COMMIT = "b02d9bb1d1a09310a992d044eae47e252beab5d3"
TRAIN = 248451
HASHES = {
    "sequences_train_validation.npy": "a42651384e720bac1dfa1a9cf6a47ad30ae574d794da242dcd5cb3e692a8ea17",
    "targets_train_validation.npy": "0ecd038fc015cbca702ac02a33da223ada72fd2756c5cb6c96b55e0461a24b12",
    "sequences_test.npy": "8134cd983e6410ba0e2e295e95f4542757b0b838f7dc7142e9ed5c494bd03aaa",
    "targets_test.npy": "936c6e570128c319bf7cf7e00ce0c6e3e23d357f33649d74fb75b64541a0a4ce",
}
# File hashes from the earlier release with separate, ordered partitions.
SPLIT_HASHES = {
    "sequences_train.npy": "b7063abd0d50241f1ba73b553bc2db424116b03651517fc7edd2cb53ba92cb79",
    "sequences_validation.npy": "9c4cb7d8ddacb21d578c8fd5636d38e713b97b8c60328f1e358468915b629d0c",
    "targets_train.npy": "503d1d656d439540c4c54cfad94e9e6be124c7e2eab0615195bbe2d16662985c",
    "targets_validation.npy": "0a99720e7d6efa646a7543b0b08ca9e69b766440e3421bb64e9db9a78e58ad59",
}


@dataclass
class Rows:
    ids: np.ndarray
    x: torch.Tensor
    y: np.ndarray


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def validate(pool, labels, test, test_labels):
    seen = set()
    for name, seqs, y in (("pool", pool, labels), ("test", test, test_labels)):
        if seqs.ndim != 1 or seqs.dtype.kind != "U" or y.shape != seqs.shape or not len(y):
            raise ValueError(f"{name}: expected aligned nonempty vectors")
        if y.dtype.kind != "f" or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise ValueError(f"{name}: expected finite IFP in [0,1]")
        unique = set(seqs.tolist())
        if len(unique) != len(seqs):
            raise ValueError(f"{name}: duplicate observations")
        if seen & unique:
            raise ValueError("Cross-partition leakage")
        seen.update(unique)
    if any(len(s) != 17 or not set(s) <= set("ATCG") for s in seen):
        raise ValueError("Invalid length or alphabet")


def encode(seqs: np.ndarray) -> torch.Tensor:
    # The verified fixed-width strings only need a character comparison, no tokenizer or special tokens.
    chars = seqs.astype("S17").view("S1").reshape(-1, 17)
    return torch.from_numpy((chars[:, None, :] == np.array(list("ATCG"), dtype="S1")[:, None]).astype(np.float32))


def recover_split(pool: np.ndarray, y: np.ndarray) -> tuple[slice, slice]:
    train, val = slice(0, TRAIN), slice(TRAIN, None)
    for name, part in (("train", train), ("validation", val)):
        for kind, values in (("sequences", pool), ("targets", y)):
            stream = io.BytesIO()
            np.save(stream, values[part], allow_pickle=False)
            file = f"{kind}_{name}.npy"
            if hashlib.sha256(stream.getvalue()).hexdigest() != SPLIT_HASHES[file]:
                raise ValueError(f"Historical assignment mismatch for {file}")
    return train, val


def published():
    original._ensure_arrays()
    arrays = {}
    for name in original.ARRAYS:
        blob = (original.DATA_DIR / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        arrays[name] = np.load(io.BytesIO(blob), allow_pickle=False)
    pool, y, test, t = (arrays[k] for k in original.ARRAYS)
    validate(pool, y, test, t)
    if (len(pool), len(test)) != (original.EXPECTED_TRAIN_VAL, original.EXPECTED_TEST):
        raise ValueError("Unexpected published counts")
    train, val = recover_split(pool, y)
    ids = np.array([f"rbs_tv_{i}" for i in range(len(pool))])
    x = encode(pool)
    rows = {
        "train": Rows(ids[train], x[train], y[train]),
        "val": Rows(ids[val], x[val], y[val]),
        "test": Rows(np.array([f"rbs_test_{i}" for i in range(len(t))]), encode(test), t),
    }

    def sources(commit, hashes):
        base = original.BASE_URL.replace(original.SAPIENS_COMMIT, commit)
        return dict(commit=commit, files={k: dict(url=f"{base}/{k}", sha256=v) for k, v in hashes.items()})

    meta = dict(
        mode="reproduction",
        source=sources(original.SAPIENS_COMMIT, HASHES),
        split_evidence=sources(SPLIT_COMMIT, SPLIT_HASHES),
        train_end_exclusive=TRAIN,
        license="CC BY-NC-ND 4.0",
        doi="10.1038/s41467-020-17222-4",
    )
    return rows, meta


def dataset(mode: str):
    if mode == "reproduction":
        rows, meta = published()
    elif mode == "smoke":
        rng = np.random.default_rng(42)
        rows = {}
        for key, n in (("train", 32), ("val", 12), ("test", 16)):
            # Continuous numerical inputs only. No DNA or experimental labels.
            rows[key] = Rows(
                np.array([f"{key}_{i}" for i in range(n)]),
                torch.from_numpy(rng.standard_normal((n, 4, 17), dtype=np.float32)),
                np.linspace(0, 1, n),
            )
        meta = dict(
            mode=mode,
            fixture_sha256=hashlib.sha256(
                b"".join(row.x.numpy().tobytes() + row.y.tobytes() for row in rows.values())
            ).hexdigest(),
        )
    else:
        raise ValueError("Unknown data mode")
    meta["counts"] = {
        k: dict(n=len(v.y), zeros=int((v.y == 0).sum()), ones=int((v.y == 1).sum())) for k, v in rows.items()
    }
    meta["fingerprint"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return rows, meta


if __name__ == "__main__":
    _, manifest = dataset("reproduction")
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(RUN / "manifest.json", manifest)
    print(manifest["counts"], manifest["fingerprint"])

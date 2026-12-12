"""Offline PromoterAtlas benchmark. Run with python -m examples.promoteratlas2026."""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from .checkpoint import audit
from .compatibility import fixture
from .provenance import HERE, manifest
from .retrospective import evaluate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("UNIT")
    checkpoint = modes.add_parser("CHECKPOINT_AUDIT", allow_abbrev=False)
    checkpoint.add_argument("--checkpoint", type=Path, required=True, help="Local original .pt file or release ZIP")
    retrospective = modes.add_parser("RETROSPECTIVE_BENCHMARK", allow_abbrev=False)
    retrospective.add_argument("--archive", type=Path, required=True, help="Zenodo 19223939 ZIP")
    retrospective.add_argument("--supplement", type=Path, required=True, help="Supplementary Data 1 CSV")
    return parser.parse_args(argv)


def serialize(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = {"mode": args.mode}
    ok = True
    try:
        m = manifest()
        report.update(
            manifest_sha256=hashlib.sha256((HERE / "manifest.json").read_bytes()).hexdigest(),
            evaluated_utc=datetime.now(timezone.utc).date().isoformat(),
            software=dict(
                python=platform.python_version(),
                torch=torch.__version__,
                numpy=np.__version__,
                synbiotorch=version("synbio-torch"),
            ),
        )
        if args.mode == "UNIT":
            report.update(fixture(m.architecture))
        elif args.mode == "CHECKPOINT_AUDIT":
            reports = audit(args.checkpoint, m)
            ok = all(r["compatible"] for r in reports)
            report["checkpoints"] = reports
        else:
            evidence, splits = evaluate(args.archive, args.supplement, m)
            report.update(evidence)
            directory = Path("runs/promoteratlas2026")
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "replayed_splits.json"
            data = serialize(splits)
            path.write_bytes(data)
            report.update(split_file=str(path), split_file_sha256=hashlib.sha256(data).hexdigest())
    except (OSError, ValueError, KeyError, BadZipFile, FloatingPointError) as exc:
        ok = False
        report["errors"] = [str(exc)]
    report["ok"] = ok
    sys.stdout.buffer.write(serialize(report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Read only pinned release bytes into PyTorch meta tensors. Never instantiate a model."""

import hashlib
import io
import math
import pickle
from pathlib import Path, PosixPath
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
from numpy._core.multiarray import scalar

from .provenance import Manifest

BUFFER = ".rotary_emb.inv_freq"


def expected_shapes(expression: bool) -> dict[str, tuple[int, ...]]:
    """Independent key and dimension contract from both archived architecture sources."""
    shapes = {}

    def layer(name: str, *shape: int) -> None:
        shapes[name + ".weight"] = shape
        shapes[name + ".bias"] = shape[:1]

    prefix = "base_model." if expression else ""
    layer(prefix + "embedding", 128, 4, 1)
    layer(prefix + "to_nucleotides", 4, 128, 1)
    for index in range(8):
        block = f"{prefix}blocks.{index}."
        layer(block + "res_block.conv1", 128, 128, 3)
        layer(block + "res_block.conv2", 128, 128, 3)
        attention = block + "rotary_attention_block"
        layer(attention + ".to_qkv", 384, 128)
        layer(attention + ".to_out", 128, 128)
        layer(attention + ".norm", 128)
        shapes[attention + BUFFER] = (8,)
        layer(block + "feed_forward_up", 256, 128)
        layer(block + "feed_forward_dn", 128, 256)
    if expression:
        layer("conv1", 128, 128, 8)
        layer("conv2", 128, 128, 8)
        layer("fc1", 64, 128 * 86)
        layer("fc2", 1, 64)
    return shapes


def inspect_state(payload: dict, expression: bool) -> dict:
    state = payload.get("model_state_dict") if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise ValueError("Expected a model_state_dict mapping")
    expected = expected_shapes(expression)
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    errors = []
    tensors = {}
    for name, t in state.items():
        if not isinstance(t, torch.Tensor):
            errors.append(f"{name} is not a tensor")
            continue
        tensors[name] = {"shape": list(t.shape), "dtype": str(t.dtype), "buffer": name.endswith(BUFFER)}
        if name in expected and (tuple(t.shape) != expected[name] or t.dtype != torch.float32):
            errors.append(f"{name} expected {expected[name]} float32")
    if missing or unexpected:
        errors.append("State keys differ from release contract")
    if expression:
        config = payload.get("normalization_params", {})
        if (
            not isinstance(config, dict)
            or not all(
                isinstance(config.get(k), (float, np.floating)) and math.isfinite(config[k]) for k in ("mean", "std")
            )
            or config["std"] <= 0
        ):
            errors.append("Invalid normalization metadata")
            config = {}
    else:
        config = payload.get("config", {})
        if not isinstance(config, dict) or config.get("architecture") != "DNATransformer":
            errors.append("Invalid base architecture")
            config = {}
        config = {k: config.get(k) for k in ("architecture", "n_point_masks", "patience")}
    return dict(
        compatible=not errors,
        errors=errors,
        missing_keys=missing,
        unexpected_keys=unexpected,
        metadata=config,
        epoch=payload.get("epoch"),
        tensors=tensors,
        parameter_count=None if errors else sum(t.numel() for k, t in state.items() if not k.endswith(BUFFER)),
    )


def audit_bytes(m: Manifest, name: str, raw: bytes, source: str) -> dict:
    pin = m.checkpoints[name]
    archive = m.archives[source]
    report = dict(
        filename=name,
        source_url=archive.url,
        version=archive.version,
        commit=archive.commit,
        member=pin.paper_member if source == "PromoterAtlas_paper" else pin.software_member,
        size=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        expected_sha256=pin.sha256,
        compatible=False,
        parameter_count=None,
        missing_keys=None,
        unexpected_keys=None,
        format=None,
    )
    try:
        pin.verify(raw, name)
        # Legacy metadata contains a POSIX path or NumPy 1.x scalar descriptors.
        # Never auto-allowlist globals from a pickle or fall back to unrestricted loading.
        expression = name != "promoteratlas-base.pt"
        allowed: list[Any] = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType]
        with torch.serialization.safe_globals(allowed if expression else [PosixPath]):
            payload = torch.load(io.BytesIO(raw), map_location="meta", weights_only=True)
        report.update(inspect_state(payload, expression))
        report["format"] = "torch.save/model_state_dict"
    except (ValueError, RuntimeError, EOFError, pickle.UnpicklingError, BadZipFile) as exc:
        report["errors"] = [str(exc)]
    return report


def audit(path: Path, m: Manifest) -> list[dict]:
    if path.suffix != ".zip":
        if path.name not in m.checkpoints:
            raise ValueError("Use the original released checkpoint filename")
        return [audit_bytes(m, path.name, path.read_bytes(), "PromoterAtlas_paper")]
    source = "PromoterAtlas" if path.stat().st_size == m.archives["PromoterAtlas"].size else "PromoterAtlas_paper"
    archive = m.archives[source]
    archive.check_file(path)
    with ZipFile(path) as z:
        reports = []
        for name, pin in m.checkpoints.items():
            member = pin.software_member if source == "PromoterAtlas" else pin.paper_member
            reports.append(audit_bytes(m, name, archive.member(z, member, pin), source))
        return reports

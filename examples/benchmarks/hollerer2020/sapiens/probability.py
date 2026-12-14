"""Beta components have shape [B,2], equally weighted mixtures [M,B,2]."""

import math

import numpy as np
import torch
from scipy.special import betainc
from torch.nn import functional as F

EPS = 1e-6


def positive(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("Expected logits [batch,2]")
    # The additive floor would underflow in half precision.
    return F.softplus(logits.to(torch.float32) if logits.dtype == torch.float16 else logits) + 1e-9


def moments(params: torch.Tensor):
    a, b = params.unbind(-1)
    mean = a / (a + b)
    return mean, mean * (1 - mean) / (a + b + 1)


def log_density(params: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if params.ndim not in (2, 3) or params.shape[-1] != 2 or y.shape != params.shape[-2:-1]:
        raise ValueError("Expected [B,2] or [M,B,2] parameters and [B] targets")
    a, b = params.unbind(-1)
    # Only the likelihood receives clipped observations. Inputs are validated at ingestion.
    return torch.distributions.Beta(a, b, validate_args=False).log_prob(y.clamp(EPS, 1 - EPS))


def nll(params: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    density = log_density(params, y)
    if density.ndim == 2:
        density = torch.logsumexp(density, dim=0) - math.log(len(params))
    return -density.mean()


def align(ids: np.ndarray, members: list[tuple[np.ndarray, np.ndarray]]) -> torch.Tensor:
    """Align each member to canonical observations, failing on duplicates, missing or extra IDs."""
    if ids.ndim != 1 or not len(ids) or not members or len(set(ids.tolist())) != len(ids):
        raise ValueError("Invalid reference IDs or empty ensemble")
    ordered = []
    for names, params in members:
        if names.shape != ids.shape or params.shape != (len(ids), 2):
            raise ValueError("Member length mismatch")
        index = {k: i for i, k in enumerate(names.tolist())}
        if len(index) != len(ids) or not all(key in index for key in ids):
            raise ValueError("Duplicate or mismatched member IDs")
        if not np.isfinite(params).all() or (params <= 0).any():
            raise ValueError("Expected positive finite shapes")
        ordered.append(params[[index[key] for key in ids]])
    return torch.as_tensor(np.stack(ordered), dtype=torch.float64)


def mixture(params: torch.Tensor) -> dict:
    if params.ndim != 3 or not params.size(0) or params.shape[-1] != 2:
        raise ValueError("Expected [members,batch,2]")
    means, variances = moments(params)
    within = variances.mean(0)
    between = means.var(dim=0, correction=0)
    return dict(
        mean=means.mean(0), within=within, between=between, total=within + between, std=(within + between).sqrt()
    )


def intervals(params: np.ndarray, y: np.ndarray, levels: np.ndarray):
    """Central intervals by inversion of the mixture CDF. PIT avoids endpoint rounding in coverage."""
    if params.ndim != 3 or params.shape[1:] != (len(y), 2) or y.ndim != 1:
        raise ValueError("Expected [members,batch,2] and [batch]")
    if not len(params) or not np.isfinite(params).all() or (params <= 0).any():
        raise ValueError("Expected positive finite shapes")
    if levels.ndim != 1 or not np.all((levels > 0) & (levels <= 1)):
        raise ValueError("Expected coverage levels in (0,1]")
    a, b = params[..., 0, None], params[..., 1, None]
    tail = (1 - levels) / 2
    probs = np.r_[tail, 1 - tail]
    lo = np.zeros((len(y), len(probs)))
    hi = np.ones_like(lo)
    for _ in range(42):
        mid = (lo + hi) / 2
        below = betainc(a, b, mid).mean(axis=0) < probs
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    lower, upper = np.split((lo + hi) / 2, 2, axis=1)
    lower[:, levels == 1] = 0
    upper[:, levels == 1] = 1
    pit = betainc(a, b, y[:, None]).mean(axis=0)
    covered = (pit >= tail) & (pit <= 1 - tail)
    return lower, upper, covered

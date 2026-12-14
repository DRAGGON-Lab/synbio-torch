"""Categorical least squares and fitting-set Type I ANOVA."""

import numpy as np

from ..data import LEVELS

ORDER = ("Minus35", "Minus10", "Spacer", "UP_element", "Background")
INTERACTION = "Minus35:Minus10"


def terms(x: np.ndarray, interaction: bool) -> dict[str, np.ndarray]:
    widths = [len(levels) - 1 for levels in LEVELS.values()]
    blocks = dict(zip(LEVELS, np.split(x, np.cumsum(widths[:-1]), axis=1), strict=True))
    result = {"intercept": np.ones((len(x), 1)), **{name: blocks[name] for name in ORDER}}
    if interaction:
        products = blocks["Minus35"][:, :, None] * blocks["Minus10"][:, None, :]
        result[INTERACTION] = products.reshape(len(x), -1)
    return result


def anova(blocks: dict[str, np.ndarray], y: np.ndarray) -> dict:
    total = previous = float(np.sum((y - y.mean()) ** 2))
    if not total:
        raise ValueError("ANOVA requires a nonconstant target")
    ss = {}
    design = blocks["intercept"]
    for key, block in blocks.items():
        if key == "intercept":
            continue
        design = np.column_stack([design, block])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = float(np.sum((y - design @ coef) ** 2))
        ss[key] = previous - residual
        previous = residual
    ss["residual"] = previous
    shares = {key: 100 * value / total for key, value in ss.items()}
    return dict(
        scale="log10",
        sum_squares=ss,
        percent=shares,
        core_percent=sum(shares[key] for key in ("Minus35", "Minus10", INTERACTION)),
    )


def least_squares(x: np.ndarray, y: np.ndarray, test: np.ndarray, interaction: bool):
    design = np.hstack(list(terms(x, interaction).values()))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    predictions = np.hstack(list(terms(test, interaction).values())) @ coef
    return predictions, dict(parameters=len(coef), rank=int(rank))

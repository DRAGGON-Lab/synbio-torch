"""Small CPU-only nnet analogue, with no dependency on the sequence model registry."""

import numpy as np
import torch
from torch import nn


def network(seed: int) -> nn.Sequential:
    rng = torch.Generator().manual_seed(seed)
    net = nn.Sequential(nn.Linear(30, 10), nn.Sigmoid(), nn.Linear(10, 1)).double()
    for parameter in net.parameters():
        nn.init.uniform_(parameter, -0.7, 0.7, generator=rng)
    return net


def objective(net: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    errors = net(x).squeeze(1) - y
    return errors.square().sum() + 0.01 * sum(p.square().sum() for p in net.parameters())


def fit_network(x: np.ndarray, y: np.ndarray, test: np.ndarray, seed: int, iterations: int = 300):
    net = network(seed)
    features, target = torch.from_numpy(x), torch.from_numpy(y)
    optimizer = torch.optim.LBFGS(
        net.parameters(), max_iter=iterations, max_eval=iterations * 5, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = objective(net, features, target)
        loss.backward()
        return loss

    optimizer.step(closure)
    state = optimizer.state[next(net.parameters())]
    with torch.no_grad():
        prediction = net(torch.from_numpy(test)).squeeze(1).numpy()
    return prediction, dict(
        parameters=sum(p.numel() for p in net.parameters()), iterations=state["n_iter"], evaluations=state["func_evals"]
    )

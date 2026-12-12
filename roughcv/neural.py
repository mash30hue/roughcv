"""Neural control variates (Paper 03 layer) and stopped martingale features for
American / Bermudan options (free-boundary paper).

Design choice: the network is used as the *integrand* of a discrete stochastic
integral, F = sum_i g(t_i, state_i) (S~_{i+1} - S~_i), with S~ the discounted price.
Because g is adapted and S~ is a martingale on the grid, E[F] = 0 exactly for any
network weights, so no basis mean has to be estimated. (Paper 03's code centres learned
bases f(U) with sample means instead; that is only approximately mean-zero.)

Stopping the integral at any stopping index tau keeps the mean at zero (optional
stopping), which gives control variates for early-exercise payoffs.

The hidden layer is a random-feature network (fixed random weights, tanh units); the
output layer is the control-variate regression itself. Its width can be set by the Neural
Spectral Dimension of Paper 03: NSD = d / (2 (1 - H)), width ~ eps^(-NSD).
"""
from __future__ import annotations

import numpy as np


def nsd(H: float, d: int = 1) -> float:
    """Neural Spectral Dimension D_H = d / (2 (1 - H)) (Paper 03)."""
    return d / (2.0 * (1.0 - H))


def nsd_width(H: float, eps: float = 0.1, d: int = 1, c: float = 4.0, cap: int = 512) -> int:
    """Network width W(eps) = c * eps^(-NSD) suggested by Paper 03, capped."""
    return int(min(cap, np.ceil(c * eps ** (-nsd(H, d)))))


def _state(sim: dict) -> np.ndarray:
    """Inputs (paths, n, k): time to maturity, log-moneyness proxy log S, and sqrt V if present."""
    t, S = sim["t"], sim["S"]
    T = t[-1]
    parts = [np.broadcast_to((T - t[:-1])[None, :], S[:, :-1].shape), np.log(S[:, :-1])]
    if "V" in sim:
        parts.append(np.sqrt(np.maximum(sim["V"][:, :-1], 0.0)))
    return np.stack(parts, axis=2)


def neural_hedge_features(sim: dict, width: int = 64, r: float = 0.0, stop_idx: np.ndarray | None = None,
                          seed: int = 12345, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random-feature neural integrands: F_j = sum_{i < tau} tanh(a_j . z_i + b_j) dS~_i, mean 0.

    ``stop_idx`` (paths,) gives each path's exercise index tau (grid index, 0..n); None = n.
    The random weights depend only on ``seed`` and ``width``, so fit and test samples share them.
    """
    z = _state(sim)
    k = z.shape[2]
    if scale is None:
        scale = np.array([1.0 / max(sim["t"][-1], 1e-12), 4.0, 4.0][:k])
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((k, width)) * scale[:, None]
    b = rng.uniform(-2.0, 2.0, width)
    disc = np.exp(-r * sim["t"])
    dS = np.diff(sim["S"] * disc[None, :], axis=1)  # discounted price increments
    if stop_idx is not None:
        live = np.arange(dS.shape[1])[None, :] < np.asarray(stop_idx)[:, None]
        dS = dS * live
    n_paths, n, _ = z.shape
    X = np.zeros((n_paths, width))
    for i in range(n):  # loop in time to keep memory at paths x width
        X += np.tanh(z[:, i, :] @ A + b) * dS[:, i : i + 1]
    return X, np.zeros(width)


def stopped_payoff(sim: dict, payoff_fn, stop_idx: np.ndarray, r: float = 0.0) -> np.ndarray:
    """Discounted payoff exp(-r t_tau) g(S_tau) for exercise indices ``stop_idx``."""
    idx = np.asarray(stop_idx)
    S_tau = sim["S"][np.arange(len(idx)), idx]
    return np.exp(-r * sim["t"][idx]) * payoff_fn(S_tau)

"""High-level entry point: price a European payoff under rough Bergomi with
a chosen control-variate family."""
from __future__ import annotations

import numpy as np

from .estimator import CVResult, apply, fit_coefficients
from .features import adapted_features, hedge_features, signature_features
from .models import RoughBergomi

PAYOFFS = {
    "log": lambda S, K: np.log(S),
    "call": lambda S, K: np.maximum(S - K, 0.0),
    "put": lambda S, K: np.maximum(K - S, 0.0),
}


def _features(sim, kind, level, strike):
    """kind: signature | hedge | hybrid | adapted | adapted+hedge (level = degree D for adapted)."""
    parts = []
    if kind in ("signature", "hybrid"):
        parts.append(signature_features(sim, level))
    if kind in ("hedge", "hybrid", "adapted+hedge"):
        parts.append(hedge_features(sim, strike))
    if kind in ("adapted", "adapted+hedge"):
        parts.append(adapted_features(sim, degree=level))
    X = np.concatenate([p[0] for p in parts], axis=1)
    m = np.concatenate([p[1] for p in parts])
    return X, m


def price(
    model: RoughBergomi,
    payoff: str = "call",
    strike: float = 1.0,
    features: str = "adapted+hedge",
    level: int = 4,
    n_fit: int = 20_000,
    n_test: int = 20_000,
    seed: int = 0,
    batch: int = 10_000,
) -> CVResult:
    """Fit on ``n_fit`` paths, price on ``n_test`` independent paths."""
    rng = np.random.default_rng(seed)
    g = PAYOFFS[payoff]

    def sample(n):
        Xs, ys = [], []
        for start in range(0, n, batch):
            sim = model.simulate(min(batch, n - start), rng)
            X, m = _features(sim, features, level, strike)
            Xs.append(X)
            ys.append(g(sim["S"][:, -1], strike))
        return np.concatenate(ys), np.concatenate(Xs), m

    y_fit, X_fit, mean = sample(n_fit)
    beta = fit_coefficients(y_fit, X_fit, mean)
    y_test, X_test, _ = sample(n_test)
    return apply(y_test, X_test, mean, beta)

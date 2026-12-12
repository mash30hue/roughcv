"""Control-variate Monte Carlo with an independent fitting sample.

Coefficients are fitted by ridge least squares on a pilot sample and frozen;
the price is then estimated on fresh paths, so the estimator is unbiased and
its confidence interval is an honest one (no in-sample optimism).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CVResult:
    price: float
    stderr: float
    plain_price: float
    plain_stderr: float
    variance_fraction: float  # leftover variance / plain variance (test sample)
    n_features: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr

    @property
    def speedup(self) -> float:
        """Equivalent number of plain-MC paths per CV path."""
        return 1.0 / self.variance_fraction


def fit_coefficients(y: np.ndarray, X: np.ndarray, mean: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    Xc = X - mean
    scale = Xc.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (Xc - Xc.mean(axis=0)) / scale
    yc = y - y.mean()
    A = Z.T @ Z / len(y) + ridge * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ yc / len(y)) / scale


def apply(y: np.ndarray, X: np.ndarray, mean: np.ndarray, beta: np.ndarray) -> CVResult:
    adj = y - (X - mean) @ beta
    n = len(y)
    return CVResult(
        price=float(adj.mean()),
        stderr=float(adj.std(ddof=1) / np.sqrt(n)),
        plain_price=float(y.mean()),
        plain_stderr=float(y.std(ddof=1) / np.sqrt(n)),
        variance_fraction=float(adj.var() / y.var()),
        n_features=int(X.shape[1]),
    )

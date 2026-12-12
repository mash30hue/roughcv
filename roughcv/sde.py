"""Model-agnostic engine: any SDE or Volterra process driven by Brownian
motion, any functional of the path. Finance and physics are both adapters.

Signature control variates only need the driving Brownian increments, so they
apply to every model here unchanged (Paper 05, Section 3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .estimator import CVResult, apply, fit_coefficients
from .features import signature_features


@dataclass
class SDE:
    """dX = drift(t, X) dt + diffusion(t, X) dW, X in R^m, W in R^d (Euler scheme).

    ``diffusion`` returns shape (paths, m, d); ``x0`` has shape (m,).
    """
    drift: Callable[[float, np.ndarray], np.ndarray]
    diffusion: Callable[[float, np.ndarray], np.ndarray]
    x0: np.ndarray
    n_brownian: int = 1
    T: float = 1.0
    n_steps: int = 64

    def simulate(self, n_paths: int, rng: np.random.Generator) -> dict:
        n, dt, m = self.n_steps, self.T / self.n_steps, len(self.x0)
        dW = rng.standard_normal((n_paths, n, self.n_brownian)) * np.sqrt(dt)
        X = np.empty((n_paths, n + 1, m))
        X[:, 0] = self.x0
        t = np.linspace(0.0, self.T, n + 1)
        for i in range(n):
            x = X[:, i]
            X[:, i + 1] = x + self.drift(t[i], x) * dt + np.einsum("pmd,pd->pm", self.diffusion(t[i], x), dW[:, i])
        return {"t": t, "dW": dW, "X": X, "dt": dt}


@dataclass
class VolterraGaussian:
    """Y_t = int_0^t K(t - s) dW_s on a grid (left-point Riemann sum), e.g.
    fractional Brownian motion of Riemann-Liouville type with
    K(u) = sqrt(2H) u^(H-1/2). Useful for anomalous diffusion and rough models."""
    kernel: Callable[[np.ndarray], np.ndarray]
    T: float = 1.0
    n_steps: int = 64

    @classmethod
    def riemann_liouville(cls, H: float, **kw) -> "VolterraGaussian":
        return cls(kernel=lambda u: np.sqrt(2 * H) * u ** (H - 0.5), **kw)

    def simulate(self, n_paths: int, rng: np.random.Generator) -> dict:
        n, dt = self.n_steps, self.T / self.n_steps
        dW = rng.standard_normal((n_paths, n, 1)) * np.sqrt(dt)
        t = np.linspace(0.0, self.T, n + 1)
        G = np.zeros((n, n))
        for i in range(1, n + 1):  # Y(t_i) = sum_{j<i} K(t_i - t_j) dW_j
            G[:i, i - 1] = self.kernel(t[i] - t[:i])
        Y = np.concatenate([np.zeros((n_paths, 1)), dW[:, :, 0] @ G], axis=1)
        return {"t": t, "dW": dW, "X": Y[:, :, None], "dt": dt}


def estimate(
    model,
    functional: Callable[[dict], np.ndarray],
    level: int = 3,
    n_fit: int = 20_000,
    n_test: int = 20_000,
    seed: int = 0,
    extra_features: Callable[[dict], tuple[np.ndarray, np.ndarray]] | None = None,
    batch: int = 10_000,
) -> CVResult:
    """Estimate E[functional(path)] with signature control variates.

    ``model`` is anything with ``simulate(n, rng) -> dict`` holding ``dW`` and
    ``dt``; ``functional`` maps that dict to one value per path. Optional
    ``extra_features`` adds problem-specific features with known means.
    """
    rng = np.random.default_rng(seed)
    d = model.simulate(1, rng)["dW"].shape[2]

    def sample(n):
        ys, Xs = [], []
        for start in range(0, n, batch):
            sim = model.simulate(min(batch, n - start), rng)
            X, m = signature_features(sim, level, channels=tuple(range(1, d + 1)))
            if extra_features is not None:
                X2, m2 = extra_features(sim)
                X, m = np.concatenate([X, X2], axis=1), np.concatenate([m, m2])
            Xs.append(X)
            ys.append(functional(sim))
        return np.concatenate(ys), np.concatenate(Xs), m

    y, X, mean = sample(n_fit)
    beta = fit_coefficients(y, X, mean)
    y2, X2, _ = sample(n_test)
    return apply(y2, X2, mean, beta)

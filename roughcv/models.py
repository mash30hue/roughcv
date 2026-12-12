"""Rough Bergomi simulation with the Riemann-sum (kappa = 0) hybrid scheme
and optimal evaluation points (Bennedsen, Lunde and Pakkanen 2017).

The scheme is an exact functional of the Brownian increments on the grid, so
signature control variates built from the same increments have no
discretisation floor (Paper 05, Section 11).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RoughBergomi:
    H: float = 0.1
    eta: float = 1.9
    rho: float = -0.9
    xi: float = 0.04
    S0: float = 1.0
    T: float = 1.0
    n_steps: int = 64

    def _kernel_weights(self) -> np.ndarray:
        n, a = self.n_steps, self.H - 0.5
        k = np.arange(1, n + 1, dtype=float)
        b = ((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a)
        return np.sqrt(2 * self.H) * (b / n * self.T) ** a

    def simulate(self, n_paths: int, rng: np.random.Generator) -> dict:
        """Return a dict with grid ``t`` (n+1), Brownian increments ``dW``
        (paths, n, 2), variance ``V`` (paths, n+1) and price ``S`` (paths, n+1)."""
        n, dt = self.n_steps, self.T / self.n_steps
        dW = rng.standard_normal((n_paths, n, 2)) * np.sqrt(dt)
        w = self._kernel_weights()
        # Y_i = sum_{k=1}^{i} w_k dW^1_{i-k+1}: lower-triangular Toeplitz product
        G = np.zeros((n, n))
        for i in range(n):
            G[: i + 1, i] = w[: i + 1][::-1]
        Y = np.concatenate([np.zeros((n_paths, 1)), dW[:, :, 0] @ G], axis=1)
        t = np.linspace(0.0, self.T, n + 1)
        varY = np.concatenate([[0.0], (w**2).cumsum() * dt])  # exact Var of scheme
        V = self.xi * np.exp(self.eta * Y - 0.5 * self.eta**2 * varY)
        dZ = self.rho * dW[:, :, 0] + np.sqrt(1 - self.rho**2) * dW[:, :, 1]
        sqV = np.sqrt(V[:, :-1])
        logS = np.concatenate(
            [np.zeros((n_paths, 1)), np.cumsum(sqV * dZ - 0.5 * V[:, :-1] * dt, axis=1)], axis=1
        )
        return {"t": t, "dW": dW, "V": V, "S": self.S0 * np.exp(logS), "dt": dt,
                "Y": Y, "varY": varY, "H": self.H}

"""Rough Bergomi simulation with a variance-matched Riemann-sum scheme.

Y_i = sum_k w_k dW_{i-k+1} with w_k^2 dt = (k dt)^(2H) - ((k-1) dt)^(2H), the exact variance that
kernel cell k carries.  So Var Y_t = t^(2H) holds exactly on the grid, for every step size.

Up to version 1.8 the weights were the optimal-point weights of the hybrid scheme with kappa = 0
(Bennedsen, Lunde and Pakkanen 2017), which lose variance of order dt^(2H) in the first cell.  For small
H that hardly shrinks with the step size and made out-of-the-money calls too cheap, by up to about
2 vol points at H = 0.05.  ``scheme="riemann"`` keeps the old weights for reproducing earlier results.

Both schemes are exact functionals of the Brownian increments on the grid, so signature control
variates built from the same increments have no discretisation floor (Paper 05, Section 11).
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
    n_steps: int = 256
    scheme: str = "matched"   # or "riemann" (versions up to 1.8)

    def _kernel_weights(self) -> np.ndarray:
        n, a = self.n_steps, self.H - 0.5
        k = np.arange(1, n + 1, dtype=float)
        if self.scheme == "matched":
            return np.sqrt((k ** (2 * self.H) - (k - 1) ** (2 * self.H)) * (self.T / n) ** (2 * self.H) * n / self.T)
        if self.scheme != "riemann":
            raise ValueError(f"unknown scheme {self.scheme!r}: use 'matched' or 'riemann'")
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

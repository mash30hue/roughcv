"""Rough Heston simulation (El Euch and Rosenbaum) with exact step-integrated
Volterra kernel weights and deterministic product-trapezoidal mean variance.

The scheme is an exact functional of the Brownian increments on the grid, so
``price()``, ``signature_features`` and ``hedge_features`` work unchanged.
(Drafted with Gemini; reviewed: kernel weights and fractional Adams weights checked.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma


@dataclass
class RoughHeston:
    """Rough Heston model:
        V_t = V0 + int_0^t K(t - s) lam (theta - V_s) ds
                 + int_0^t K(t - s) nu sqrt(V_s) dW_s,
        K(u) = u^(H - 1/2) / Gamma(H + 1/2),
        dS_t = S_t sqrt(V_t) (rho dW_t + sqrt(1 - rho^2) dW_t^perp).
    """
    H: float = 0.1
    lam: float = 0.3
    theta: float = 0.02
    nu: float = 0.3
    rho: float = -0.7
    V0: float = 0.02
    S0: float = 1.0
    T: float = 1.0
    n_steps: int = 128

    def _kernel_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact step-integrated drift weights ``a`` and noise weights ``b`` for lags k = 1..n."""
        n, dt, H = self.n_steps, self.T / self.n_steps, self.H
        k = np.arange(1, n + 1, dtype=float)
        # Drift: int_{(k-1)dt}^{k dt} u^(H-1/2) / Gamma(H+1/2) du
        a = (dt ** (H + 0.5) / gamma(H + 1.5)) * (k ** (H + 0.5) - (k - 1.0) ** (H + 0.5))
        # Noise (multiplying dW_j): sqrt((1/dt) int_{(k-1)dt}^{k dt} K(u)^2 du)
        b = (dt ** (H - 0.5) / (gamma(H + 0.5) * np.sqrt(2.0 * H))) * np.sqrt(
            k ** (2.0 * H) - (k - 1.0) ** (2.0 * H)
        )
        return a, b

    def lift_weights(self, n_factors: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Abi Jaber & El Euch (2019) geometric-grid weights (c, x): K(u) ~ sum_k c_k exp(-x_k u)."""
        alpha = self.H + 0.5
        if abs(self.H - 0.5) < 1e-12:
            return np.array([1.0]), np.array([0.0])
        r = 1.0 + 10.0 * (n_factors ** -0.9)
        k = np.arange(1, n_factors + 1, dtype=float)
        eta = np.concatenate([[0.0], r ** (k - n_factors / 2.0)])
        lo, hi = eta[:-1], eta[1:]
        c = (hi ** (1.0 - alpha) - lo ** (1.0 - alpha)) / (gamma(alpha) * gamma(1.0 - alpha) * (1.0 - alpha))
        x = ((1.0 - alpha) / (2.0 - alpha)) * (
            (hi ** (2.0 - alpha) - lo ** (2.0 - alpha)) / (hi ** (1.0 - alpha) - lo ** (1.0 - alpha))
        )
        return c, x

    def _simulate_euler(self, n_paths, dW, dt):
        n = self.n_steps
        a, b = self._kernel_weights()
        a_rev, b_rev = a[::-1], b[::-1]
        V = np.empty((n_paths, n + 1)); V[:, 0] = self.V0
        drift_terms = np.empty((n_paths, n)); diff_terms = np.empty((n_paths, n))
        for i in range(n):
            v_pos = np.maximum(V[:, i], 0.0)
            drift_terms[:, i] = self.lam * (self.theta - v_pos)
            diff_terms[:, i] = self.nu * np.sqrt(v_pos) * dW[:, i, 0]
            V[:, i + 1] = (self.V0 + drift_terms[:, : i + 1] @ a_rev[n - 1 - i :]
                           + diff_terms[:, : i + 1] @ b_rev[n - 1 - i :])
        return V

    def _simulate_lift(self, n_paths, dW, t, dt, n_factors=20):
        """Multi-factor lift: V = g(t) + sum_k c_k U^k, dU^k = (-x_k U^k - lam V) dt + nu sqrt(V) dW,
        with backward-Euler steps in U and V (Abi Jaber 2019), then V^+ ."""
        n = self.n_steps
        c, x = self.lift_weights(n_factors=n_factors)
        safe_x = np.where(x[:, None] == 0.0, 1.0, x[:, None])
        int_K = np.where(x[:, None] == 0.0, t[None, :], -np.expm1(-x[:, None] * t[None, :]) / safe_x)
        g = self.V0 + self.lam * self.theta * (c[:, None] * int_K).sum(axis=0)
        inv_denom_k = 1.0 / (1.0 + x * dt)
        w_k = c * inv_denom_k
        sum_w = float(w_k.sum())
        v_denom = 1.0 + self.lam * dt * sum_w
        U = np.zeros((n_paths, len(c)))
        V = np.empty((n_paths, n + 1)); V[:, 0] = self.V0
        for i in range(n):
            v_pos = np.maximum(V[:, i], 0.0)
            noise = self.nu * np.sqrt(v_pos) * dW[:, i, 0]
            V_next = np.maximum((g[i + 1] + U @ w_k + sum_w * noise) / v_denom, 0.0)
            V[:, i + 1] = V_next
            U = (U - self.lam * dt * V_next[:, None] + noise[:, None]) * inv_denom_k[None, :]
        return V

    def simulate(self, n_paths: int, rng: np.random.Generator, scheme: str = "lift", n_factors: int = 20) -> dict:
        """Return t, dt, dW (paths, n, 2), V, S. scheme: "lift" (default; multi-factor lift, V >= 0) or "euler" (Volterra Euler; V can go negative)."""
        n, dt = self.n_steps, self.T / self.n_steps
        t = np.linspace(0.0, self.T, n + 1)
        dW = rng.standard_normal((n_paths, n, 2)) * np.sqrt(dt)
        if scheme == "euler":
            V = self._simulate_euler(n_paths, dW, dt)
        elif scheme == "lift":
            V = self._simulate_lift(n_paths, dW, t, dt, n_factors=n_factors)
        else:
            raise ValueError(f"Unknown scheme {scheme!r}; expected 'euler' or 'lift'")
        V_pos = np.maximum(V[:, :-1], 0.0)
        dZ = self.rho * dW[:, :, 0] + np.sqrt(1.0 - self.rho**2) * dW[:, :, 1]
        logS = np.concatenate(
            [np.zeros((n_paths, 1)), np.cumsum(np.sqrt(V_pos) * dZ - 0.5 * V_pos * dt, axis=1)], axis=1)
        return {"t": t, "dt": dt, "dW": dW, "V": V, "S": self.S0 * np.exp(logS)}

    def mean_variance(self, t_grid: float | np.ndarray, n_fine: int = 1024) -> float | np.ndarray:
        """Solve m(t) = V0 + int_0^t K(t-s) lam (theta - m(s)) ds via product-trapezoidal
        (fractional Adams-Moulton) integration on a fine grid; return E[V_t] at ``t_grid``."""
        scalar = np.ndim(t_grid) == 0
        t_arr = np.atleast_1d(np.asarray(t_grid, dtype=float))
        t_max = float(np.max(t_arr))
        if t_max == 0.0:
            res = np.full_like(t_arr, self.V0)
            return float(res[0]) if scalar else res

        alpha = self.H + 0.5
        h = t_max / n_fine
        s = np.linspace(0.0, t_max, n_fine + 1)
        m = np.empty(n_fine + 1, dtype=float)
        m[0] = self.V0

        pref = (h**alpha) / gamma(alpha + 2.0)
        idx = np.arange(n_fine + 1, dtype=float)
        p_ap1 = idx ** (alpha + 1.0)
        lags = np.arange(1, n_fine, dtype=float)
        w_int = (lags + 1.0) ** (alpha + 1.0) + (lags - 1.0) ** (alpha + 1.0) - 2.0 * (lags ** (alpha + 1.0))
        w_int_rev = w_int[::-1]

        denom = 1.0 + self.lam * pref
        rhs_const = self.V0 + self.lam * self.theta * (s**alpha) / gamma(alpha + 1.0)

        for i in range(1, n_fine + 1):
            w0 = p_ap1[i - 1] - (i - 1.0 - alpha) * (i**alpha)
            acc = w0 * m[0]
            if i > 1:
                acc += float(np.dot(m[1:i], w_int_rev[n_fine - i :]))
            m[i] = (rhs_const[i] - self.lam * pref * acc) / denom

        res = np.interp(t_arr, s, m)
        return float(res[0]) if scalar else res

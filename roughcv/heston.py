"""Heston model and the spectral (Stein / orthogonal-polynomial) control
variates of Sharma, *Spectral Variance Reduction for Monte Carlo under Heston*.

The control variates are polynomials in the terminal log-price X_T and the
time-averaged log-price U = (1/T) int_0^T X_t dt. Their means must be known
exactly. We get them from the polynomial-diffusion property: the state
Z = (X, v, Y) with dY = X dt has a generator that maps polynomials of degree
<= n into themselves, so E[p(Z_T)] = p^T exp(T G) applied at Z_0
(Cuchiero, Keller-Ressel and Teichmann 2012). These are the moments of the
continuous-time process; the Euler scheme adds only its usual O(dt) weak
error, the same order as plain Monte Carlo's discretisation bias.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np
from scipy.linalg import expm


@dataclass
class Heston:
    kappa: float = 1.5
    theta: float = 0.04
    sigma: float = 0.5
    rho: float = -0.7
    v0: float = 0.04
    r: float = 0.0
    S0: float = 1.0
    T: float = 1.0
    n_steps: int = 200

    # ---- simulation: full-truncation Euler on v, log-Euler on S -------------
    def simulate(self, n_paths: int, rng: np.random.Generator) -> dict:
        n, dt = self.n_steps, self.T / self.n_steps
        dW = rng.standard_normal((n_paths, n, 2)) * np.sqrt(dt)
        dB = self.rho * dW[:, :, 1] + np.sqrt(1 - self.rho**2) * dW[:, :, 0]  # drives X
        X = np.empty((n_paths, n + 1)); V = np.empty((n_paths, n + 1))
        X[:, 0] = np.log(self.S0); V[:, 0] = self.v0
        for i in range(n):
            vp = np.maximum(V[:, i], 0.0)
            X[:, i + 1] = X[:, i] + (self.r - 0.5 * vp) * dt + np.sqrt(vp) * dB[:, i]
            V[:, i + 1] = V[:, i] + self.kappa * (self.theta - vp) * dt + self.sigma * np.sqrt(vp) * dW[:, i, 1]
        U = 0.5 * (X[:, :-1] + X[:, 1:]).mean(axis=1)  # trapezoid for (1/T) int X dt
        return {"t": np.linspace(0, self.T, n + 1), "dW": dW, "dt": dt, "X": X, "V": V,
                "S": np.exp(X), "U": U}

    # ---- exact polynomial moments of (X_T, v_T, Y_T) -------------------------
    def moments(self, degree: int, tilt: float = 0.0) -> dict[tuple[int, int, int], float]:
        """E[X_T^a v_T^b Y_T^c] for a+b+c <= degree, Y_T = int_0^T X_t dt.

        With tilt th != 0 the moments are under Q_th (dQ/dP = e^{th X_T} / E[e^{th X_T}]).  Q is again
        polynomial: X gets extra drift (th + rho sigma C(T-t)) v and v gets sigma (rho th + sigma C(T-t)) v,
        so the generator is time-dependent and the moments are a product of matrix exponentials over the
        same piecewise-constant C grid that simulate_tilted uses (exact for that Q)."""
        basis = [m for m in product(range(degree + 1), repeat=3) if sum(m) <= degree]
        idx = {m: i for i, m in enumerate(basis)}
        k, th, s, rho, r = self.kappa, self.theta, self.sigma, self.rho, self.r
        G = np.zeros((len(basis), len(basis)))  # column j = G applied to monomial j

        def add(target, coef, j):
            if coef != 0 and min(target) >= 0:
                G[idx[target], j] += coef

        for j, (a, b, c) in enumerate(basis):
            add((a - 1, b, c), r * a, j)                    # r d/dx
            add((a - 1, b + 1, c), -0.5 * a, j)             # -v/2 d/dx
            add((a, b - 1, c), k * th * b, j)               # kappa theta d/dv
            add((a, b, c), -k * b, j)                       # -kappa v d/dv
            add((a + 1, b, c - 1), c, j)                    # x d/dy
            add((a - 2, b + 1, c), 0.5 * a * (a - 1), j)    # v/2 d2/dx2
            add((a, b - 1, c), 0.5 * s**2 * b * (b - 1), j) # sigma^2 v/2 d2/dv2
            add((a - 1, b, c), rho * s * a * b, j)          # rho sigma v d2/dxdv
        x0 = np.log(self.S0)
        z0 = np.array([x0**a * self.v0**b * 0.0**c for (a, b, c) in basis])
        if tilt == 0.0:
            # E[m_j(Z_T)] = (exp(T G) e_j) evaluated at z0
            E = z0 @ expm(self.T * G)
            return {m: float(E[idx[m]]) for m in basis}
        Gx, Gv = np.zeros_like(G), np.zeros_like(G)          # v d/dx and v d/dv
        for j, (a, b, c) in enumerate(basis):
            if a >= 1 and (a - 1, b + 1, c) in idx:
                Gx[idx[(a - 1, b + 1, c)], j] += a
            if b >= 1:
                Gv[j, j] += b
        taus, _, C = _riccati(self, tilt)
        n, dt = self.n_steps, self.T / self.n_steps
        Ct = np.interp(self.T - np.linspace(0, self.T, n + 1), taus, C)
        P = np.eye(len(basis))
        for i in range(n):
            Gi = G + (tilt + rho * s * Ct[i]) * Gx + s * (rho * tilt + s * Ct[i]) * Gv
            P = P @ expm(dt * Gi)
        E = z0 @ P
        return {m: float(E[idx[m]]) for m in basis}


def spectral_features(sim: dict, model: Heston, degree: int = 4,
                      center: tuple[float, float] | None = None,
                      scale: tuple[float, float] | None = None, tilt: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Monomials ((X_T-cx)/sx)^a ((U-cu)/su)^c, 1 <= a+c <= degree, with exact means (under Q_tilt)."""
    T = model.T
    mom = model.moments(degree, tilt)
    cx, cu = center if center is not None else (np.log(model.S0), np.log(model.S0))
    sx, su = scale if scale is not None else (np.sqrt(model.v0 * T), np.sqrt(model.v0 * T / 3))
    XT, U = sim["X"][:, -1], sim["U"]
    cols, means = [], []
    for a in range(degree + 1):
        for c in range(degree + 1 - a):
            if a + c == 0:
                continue
            cols.append(((XT - cx) / sx) ** a * ((U - cu) / su) ** c)
            # E[(X-cx)^a (Y/T-cu)^c] by binomial expansion in raw moments of X_T, Y_T
            m = 0.0
            for i in range(a + 1):
                for j in range(c + 1):
                    m += (comb(a, i) * (-cx) ** (a - i) * comb(c, j) * (-cu) ** (c - j)
                          * mom[(i, 0, j)] / T**j)
            means.append(m / (sx**a * su**c))
    return np.stack(cols, axis=1), np.array(means)


# ---- Exponential-tilt importance sampling (Heston paper, Section 4) -------------
from scipy.integrate import solve_ivp  # noqa: E402


def _riccati(model: Heston, th: float, n_grid: int = 2001):
    """A(tau), C(tau) with E[e^{th X_T} | F_t] = exp(th X_t + A(T-t) + C(T-t) v_t):
    C' = (th^2 - th)/2 + (rho sigma th - kappa) C + sigma^2 C^2 / 2,  A' = th r + kappa theta C."""
    k, s, rho, r, vt = model.kappa, model.sigma, model.rho, model.r, model.theta

    def f(_, y):
        A, C = y
        return [th * r + k * vt * C, 0.5 * (th**2 - th) + (rho * s * th - k) * C + 0.5 * s**2 * C**2]

    taus = np.linspace(0.0, model.T, n_grid)
    sol = solve_ivp(f, (0.0, model.T), [0.0, 0.0], t_eval=taus, rtol=1e-11, atol=1e-13)
    if not sol.success or sol.y.shape[1] != n_grid:
        raise ValueError(f"tilt theta={th} explodes before T (moment explosion)")
    return taus, sol.y[0], sol.y[1]


def log_mgf(model: Heston, th: float) -> float:
    """Lambda(th) = log E[exp(th X_T)] (closed form via the Riccati system)."""
    _, A, C = _riccati(model, th)
    return float(th * np.log(model.S0) + A[-1] + C[-1] * model.v0)


def simulate_tilted(model: Heston, th: float, n_paths: int, rng: np.random.Generator) -> dict:
    """Simulate under Q_th with dQ/dP = exp(th X_T - Lambda(th)). By Girsanov, under Q
    dB gets drift (th + rho sigma C(tau)) sqrt(v) and dW^v gets drift (rho th + sigma C(tau)) sqrt(v).
    The returned dict has the same keys as Heston.simulate plus ``weight`` = dP/dQ."""
    taus, _, C = _riccati(model, th)
    n, dt = model.n_steps, model.T / model.n_steps
    t = np.linspace(0, model.T, n + 1)
    Ct = np.interp(model.T - t, taus, C)
    dW = rng.standard_normal((n_paths, n, 2)) * np.sqrt(dt)
    dB = model.rho * dW[:, :, 1] + np.sqrt(1 - model.rho**2) * dW[:, :, 0]
    X = np.empty((n_paths, n + 1)); V = np.empty((n_paths, n + 1))
    X[:, 0] = np.log(model.S0); V[:, 0] = model.v0
    for i in range(n):
        vp = np.maximum(V[:, i], 0.0)
        X[:, i + 1] = X[:, i] + (model.r - 0.5 * vp + (th + model.rho * model.sigma * Ct[i]) * vp) * dt + np.sqrt(vp) * dB[:, i]
        V[:, i + 1] = (V[:, i] + (model.kappa * (model.theta - vp) + model.sigma * (model.rho * th + model.sigma * Ct[i]) * vp) * dt
                       + model.sigma * np.sqrt(vp) * dW[:, i, 1])
    U = 0.5 * (X[:, :-1] + X[:, 1:]).mean(axis=1)
    weight = np.exp(-th * X[:, -1] + log_mgf(model, th))
    return {"t": t, "dW": dW, "dt": dt, "X": X, "V": V, "S": np.exp(X), "U": U, "weight": weight}


def optimal_tilt(model: Heston, payoff, n_pilot: int = 4_000, grid=None, seed: int = 0) -> float:
    """Pick th minimising Var_Q(Y w), measured on a short pilot run under each candidate Q_th.
    (Estimating E_P[Y^2 e^{-th X_T}] from plain paths instead is unreliable for large th:
    it is dominated by a handful of paths.)

    Both directions are searched: th > 0 pushes paths up (out-of-the-money calls), th < 0
    pushes them down (out-of-the-money puts).  A tilt is only eligible if its pilot sees the
    payoff on enough paths and its estimate agrees with the untilted pilot; otherwise a tilt
    that misses the payoff region would look like "zero variance"."""
    grid = np.concatenate([np.arange(-16.0, 0.0, 1.0), np.arange(0.0, 16.5, 1.0)]) if grid is None else grid
    min_hits = max(20, n_pilot // 100)
    base = payoff(model.simulate(n_pilot, np.random.default_rng(seed + 1)))
    base_mean, base_se = base.mean(), base.std(ddof=1) / np.sqrt(n_pilot)
    best, best_val = 0.0, np.inf
    for th in grid:
        try:
            sim = simulate_tilted(model, float(th), n_pilot, np.random.default_rng(seed)) if th != 0.0 else \
                {**model.simulate(n_pilot, np.random.default_rng(seed)), "weight": np.ones(n_pilot)}
        except (ValueError, FloatingPointError):
            continue
        w = sim["weight"]
        if not np.all(np.isfinite(w)) or abs(w.mean() - 1.0) > 3 * w.std() / np.sqrt(len(w)) + 0.01:
            continue  # likelihood ratio no longer reliable at this tilt (heavy tails)
        y = payoff(sim)
        if np.count_nonzero(y) < min_hits:
            continue  # the pilot barely sees the payoff: its variance estimate is meaningless
        yw = y * w
        se = yw.std(ddof=1) / np.sqrt(n_pilot)
        if base_se > 0 and abs(yw.mean() - base_mean) > 4 * np.hypot(se, base_se):
            continue  # disagrees with plain Monte Carlo: reject
        val = np.var(yw)
        if val < best_val:
            best, best_val = float(th), val
    return best


def price_heston(model: Heston, payoff, tilt: float | str | None = "auto", degree: int | None = None,
                 n_fit: int = 20_000, n_test: int = 20_000, seed: int = 0):
    """Heston pricing with importance sampling (tilt) and spectral control variates.

    Under Q the CV features are f(Z) with their exact Q-moments (Q is again polynomial). ``tilt=None`` or 0 turns IS off; degree=0 turns CVs off."""
    th = optimal_tilt(model, payoff, seed=seed + 99) if tilt == "auto" else float(tilt or 0.0)
    rng = np.random.default_rng(seed)
    if tilt == "auto" and degree is None and th != 0.0:
        # IS only pays off out of the money; at the money plain spectral CVs win. Compare the two
        # on small independent pilots (per-path variance, same cost model) and keep the better one.
        prng = np.random.default_rng(seed + 7)
        n_p = 4_000
        a = _heston_run(model, payoff, 0.0, _auto_degree(0.0), n_p, n_p, prng)
        b = _heston_run(model, payoff, th, _auto_degree(th), n_p, n_p, prng)
        if a.stderr <= 1.25 * b.stderr or not b.stderr > 0:   # tilt only for a clear win (cost, simplicity)
            th = 0.0
    if degree is None:
        degree = _auto_degree(th)
    res = _heston_run(model, payoff, th, degree, n_fit, n_test, rng)
    if th != 0.0:
        # Report the gain against plain (untilted, no-CV) Monte Carlo with the same number of paths,
        # estimating the plain payoff variance on an independent P-sample.
        y0 = payoff(model.simulate(min(n_test, 20_000), np.random.default_rng(seed + 11)))
        res.plain_stderr = float(y0.std(ddof=1) / np.sqrt(n_test))
        res.plain_price = float(y0.mean())
        res.variance_fraction = float((res.stderr / res.plain_stderr) ** 2) if res.plain_stderr > 0 else 1.0
    res.tilt = th
    return res


def _auto_degree(th: float) -> int:
    # Control variates use exact Q-moments (Heston.moments(tilt=th)), so they stay unbiased under any tilt.
    # (Before: weighted features f(Z) w with P-moments drifted under strong tilts, forcing degree 0 at th > 3.)
    return 4


def _heston_run(model, payoff, th, degree, n_fit, n_test, rng):
    from .estimator import apply, fit_coefficients

    def sample(n):
        sim = simulate_tilted(model, th, n, rng) if th != 0.0 else {**model.simulate(n, rng), "weight": None}
        w = sim["weight"] if sim["weight"] is not None else np.ones(n)
        y = payoff(sim) * w
        if degree > 0:
            # plain features f(Z) with their exact means under the sampling measure (Q_th when tilted);
            # no likelihood-ratio weighting, so the discretised weight cannot bias the control variates
            F, mu = spectral_features(sim, model, degree, tilt=th)
            return y, F, mu
        return y, np.zeros((n, 0)), np.zeros(0)

    y1, X1, mu = sample(n_fit)
    beta = fit_coefficients(y1, X1, mu) if X1.shape[1] else np.zeros(0)
    y2, X2, _ = sample(n_test)
    return apply(y2, X2, mu, beta)

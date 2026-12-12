"""Multivariate exponential Hawkes process for limit-order-book (LOB) modeling:
simulation (Ogata thinning), MLE fitting, and compensated-martingale control variates.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Callable

import numpy as np
from scipy.optimize import minimize

from .estimator import CVResult, apply, fit_coefficients


@dataclass
class HawkesProcess:
    """d-dimensional exponential Hawkes process:
        lambda_i(t) = mu_i + sum_{j=1}^d sum_{t_k^(j) < t} alpha_{ij} exp(-beta_{ij} (t - t_k^(j))).
    """
    mu: np.ndarray      # shape (d,), baseline intensities > 0
    alpha: np.ndarray   # shape (d, d), excitation matrix >= 0
    beta: np.ndarray    # shape (d, d), decay matrix > 0
    T: float = 10.0

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=float)
        self.alpha = np.asarray(self.alpha, dtype=float)
        self.beta = np.asarray(self.beta, dtype=float)
        d = self.mu.shape[0]
        if self.alpha.shape != (d, d) or self.beta.shape != (d, d):
            raise ValueError(f"alpha and beta must have shape ({d}, {d})")
        if np.any(self.mu <= 0) or np.any(self.alpha < 0) or np.any(self.beta <= 0):
            raise ValueError("Require mu > 0, alpha >= 0, beta > 0")

    @property
    def dim(self) -> int:
        return int(self.mu.shape[0])

    @property
    def branching_matrix(self) -> np.ndarray:
        """G_{ij} = alpha_{ij} / beta_{ij}."""
        return self.alpha / self.beta

    @property
    def branching_ratio(self) -> float:
        """Spectral radius of G; process is stationary iff < 1."""
        return float(np.max(np.abs(np.linalg.eigvals(self.branching_matrix))))

    def simulate_one(self, rng: np.random.Generator) -> dict:
        """Simulate a single path on [0, T] via Ogata's thinning algorithm."""
        d = self.dim
        t = 0.0
        R = np.zeros((d, d), dtype=float)
        times: list[float] = []
        marks: list[int] = []
        lam_pre: list[np.ndarray] = []

        while True:
            lam_bar = float(self.mu.sum() + (self.alpha * R).sum())
            if lam_bar <= 0.0:
                break
            dt = rng.exponential(1.0 / lam_bar)
            t_next = t + dt
            if t_next >= self.T:
                break
            R *= np.exp(-self.beta * dt)
            lam = self.mu + (self.alpha * R).sum(axis=1)
            lam_sum = float(lam.sum())
            t = t_next
            if rng.random() * lam_bar < lam_sum:
                m = int(rng.choice(d, p=lam / lam_sum))
                times.append(t)
                marks.append(m)
                lam_pre.append(lam.copy())
                R[:, m] += 1.0

        return {
            "times": np.asarray(times, dtype=float),
            "marks": np.asarray(marks, dtype=int),
            "lam_pre": np.asarray(lam_pre, dtype=float).reshape(-1, d),
            "T": self.T,
            "dim": d,
        }

    def simulate(self, n_paths: int, rng: np.random.Generator) -> list[dict]:
        """Simulate ``n_paths`` independent realizations (vectorised thinning, see simulate_batch)."""
        return batch_to_paths(simulate_batch(self, n_paths, rng))

    def log_likelihood(self, times: np.ndarray, marks: np.ndarray, T: float | None = None) -> float:
        """Exact recursive log-likelihood of a single realization on [0, T]."""
        T = self.T if T is None else float(T)
        d = self.dim
        R = np.zeros((d, d), dtype=float)
        t_prev = 0.0
        ll = 0.0

        for t, m in zip(times, marks):
            dt = t - t_prev
            if dt > 0.0:
                R *= np.exp(-self.beta * dt)
            lam_m = self.mu[m] + float(np.dot(self.alpha[m], R[m]))
            if lam_m <= 0.0:
                return -np.inf
            ll += np.log(lam_m)
            R[:, m] += 1.0
            t_prev = t

        comp = float(self.mu.sum() * T)
        if len(times) > 0:
            rem = T - times[:, None]
            for j in range(d):
                mask = marks == j
                if np.any(mask):
                    comp += float(
                        np.sum(
                            (self.alpha[:, j] / self.beta[:, j])[None, :]
                            * (1.0 - np.exp(-self.beta[:, j][None, :] * rem[mask]))
                        )
                    )
        return float(ll - comp)


@dataclass
class HawkesFitResult:
    model: HawkesProcess
    log_likelihood: float
    branching_ratio: float
    success: bool
    message: str


def fit_hawkes(
    times: np.ndarray,
    marks: np.ndarray,
    T: float,
    dim: int,
    init: HawkesProcess | None = None,
) -> HawkesFitResult:
    """Maximum-likelihood estimation of a d-dimensional exponential Hawkes process."""
    times = np.asarray(times, dtype=float)
    marks = np.asarray(marks, dtype=int)

    if init is None:
        rates = np.array([max(np.sum(marks == i) / T, 1e-2) for i in range(dim)])
        mu0 = 0.5 * rates
        beta0 = np.full((dim, dim), 2.0)
        alpha0 = np.full((dim, dim), 0.3 / dim)
    else:
        mu0, alpha0, beta0 = init.mu, init.alpha, init.beta

    x0 = np.concatenate([np.log(mu0), np.log(np.maximum(alpha0.ravel(), 1e-6)), np.log(beta0.ravel())])

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = np.exp(x[:dim])
        alpha = np.exp(x[dim : dim + dim * dim]).reshape(dim, dim)
        beta = np.exp(x[dim + dim * dim :]).reshape(dim, dim)
        return mu, alpha, beta

    def neg_ll(x: np.ndarray) -> float:
        mu, alpha, beta = unpack(x)
        if np.any(mu > 1e6) or np.any(alpha > 1e6) or np.any(beta > 1e6):
            return 1e12
        val = HawkesProcess(mu, alpha, beta, T=T).log_likelihood(times, marks, T=T)
        return -val if np.isfinite(val) else 1e12

    res = minimize(neg_ll, x0, method="L-BFGS-B")
    mu, alpha, beta = unpack(res.x)
    fitted = HawkesProcess(mu, alpha, beta, T=T)
    return HawkesFitResult(
        model=fitted,
        log_likelihood=float(-res.fun),
        branching_ratio=fitted.branching_ratio,
        success=bool(res.success),
        message=str(res.message),
    )


def _poly_monomials(poly_degree: int, base_degree: int) -> list[tuple[int, int]]:
    """Return (p, q) exponent pairs for f(s, D) = s^p * D^q with 1 <= p + q <= poly_degree,
    skipping pure time powers (p, 0) already covered by base_degree."""
    pairs: list[tuple[int, int]] = []
    for total in range(1, poly_degree + 1):
        for q in range(total, -1, -1):
            p = total - q
            if q == 0 and p <= base_degree:
                continue
            pairs.append((p, q))
    return pairs


def _int_sp_exp(t0, t1, beta, exp_bdt, max_p, pascal):
    """Exact int_{t0}^{t1} s^p exp(-beta (s - t0)) ds for p = 0..max_p.

    J_k = int_0^dt u^k e^{-beta u} du by the recurrence J_k = (k J_{k-1} - dt^k e^{-beta dt}) / beta,
    with a 5-term Taylor series when beta*dt < 1e-3; then s^p = sum_k C(p,k) t0^(p-k) u^k.
    """
    dt = t1 - t0
    bdt = beta * dt
    small = bdt < 1e-3
    J = np.empty((max_p + 1,) + beta.shape, dtype=float)
    J[0] = np.where(
        small,
        dt * (1.0 - bdt / 2.0 + (bdt**2) / 6.0 - (bdt**3) / 24.0 + (bdt**4) / 120.0),
        -np.expm1(-bdt) / beta,
    )
    dt_pow = dt
    for k in range(1, max_p + 1):
        dt_pow_next = dt_pow * dt
        taylor = dt_pow_next * (
            1.0 / (k + 1)
            - bdt / (k + 2)
            + (bdt**2) / (2.0 * (k + 3))
            - (bdt**3) / (6.0 * (k + 4))
            + (bdt**4) / (24.0 * (k + 5))
        )
        J[k] = np.where(small, taylor, (k * J[k - 1] - dt_pow * exp_bdt) / beta)
        dt_pow = dt_pow_next
    if max_p == 0:
        return J
    Ip = np.empty_like(J)
    Ip[0] = J[0]
    t0_pows = [1.0]
    for _ in range(max_p):
        t0_pows.append(t0_pows[-1] * t0)
    for p in range(1, max_p + 1):
        acc = J[p].copy()
        row = pascal[p]
        for k in range(p):
            acc += row[k] * t0_pows[p - k] * J[k]
        Ip[p] = acc
    return Ip


def _path_martingale_features(model, path, degree=1, include_intensity=True, poly_degree=2):
    """Exact zero-mean compensated-martingale features for one Hawkes path:
      1. M_T^(i) = N_T^(i) - int_0^T lambda_i(s) ds
      2. (if degree >= 1) int_0^T s dM_s^(i)
      3. (if include_intensity) int_0^T lambda_i(s-) dM_s^(i)
      4. (if poly_degree >= 1) int_0^T s^p D_{s-}^q dM_s^(i), 1 <= p + q <= poly_degree,
         D = N^(0) - N^(1) (or N^(0) when d = 1), the running order-flow imbalance.
    All integrands are predictable, so every feature has mean exactly zero.
    """
    d, T = model.dim, model.T
    times, marks, lam_pre = path["times"], path["marks"], path["lam_pre"]
    mu, alpha, beta = model.mu, model.alpha, model.beta

    N_T = np.array([np.sum(marks == i) for i in range(d)], dtype=float)
    Lam_0 = mu * T
    Lam_1 = 0.5 * mu * T**2 if degree >= 1 else None

    if len(times) > 0:
        for j in range(d):
            tj = times[marks == j]
            if len(tj) == 0:
                continue
            dt_end = T - tj[:, None]
            bij = beta[:, j][None, :]
            aij = alpha[:, j][None, :]
            exp_end = np.exp(-bij * dt_end)
            Lam_0 += np.sum((aij / bij) * (1.0 - exp_end), axis=0)
            if degree >= 1:
                inv_b = 1.0 / bij
                inv_b2 = inv_b**2
                int_s = (tj[:, None] * inv_b + inv_b2) - exp_end * (T * inv_b + inv_b2)
                Lam_1 += np.sum(aij * int_s, axis=0)

    feats = [N_T - Lam_0]
    if degree >= 1:
        sum_t = np.array([times[marks == i].sum() for i in range(d)], dtype=float)
        feats.append(sum_t - Lam_1)

    poly_pairs = _poly_monomials(poly_degree, degree) if poly_degree > 0 else []
    n_poly = len(poly_pairs)
    if include_intensity or n_poly > 0:
        if include_intensity:
            int_lam_dN = np.array(
                [lam_pre[marks == i, i].sum() if len(times) > 0 else 0.0 for i in range(d)],
                dtype=float,
            )
            int_lam2 = np.zeros(d, dtype=float)
            b_sum = beta[:, :, None] + beta[:, None, :]
        if n_poly > 0:
            max_p = max(p for p, _ in poly_pairs)
            pascal = [[float(comb(p, k)) for k in range(p + 1)] for p in range(max_p + 1)]
            poly_dN = np.zeros((n_poly, d), dtype=float)
            poly_ds = np.zeros((n_poly, d), dtype=float)
            D_curr = 0.0

        R = np.zeros((d, d), dtype=float)
        t_prev = 0.0
        n_ev = len(times)
        all_t = np.append(times, T)
        for idx, t_curr in enumerate(all_t):
            dt = float(t_curr - t_prev)
            if dt > 0.0:
                c = alpha * R
                exp_b = np.exp(-beta * dt)
                if include_intensity:
                    int_lam2 += (mu**2) * dt
                    int_lam2 += 2.0 * mu * np.sum(c * (1.0 - exp_b) / beta, axis=1)
                    c_prod = c[:, :, None] * c[:, None, :]
                    int_lam2 += np.sum(c_prod * (1.0 - np.exp(-b_sum * dt)) / b_sum, axis=(1, 2))
                if n_poly > 0:
                    Ip = _int_sp_exp(t_prev, float(t_curr), beta, exp_b, max_p, pascal)
                    int_sp_lam = np.empty((max_p + 1, d), dtype=float)
                    for p in range(max_p + 1):
                        base_int = mu * ((t_curr ** (p + 1) - t_prev ** (p + 1)) / (p + 1))
                        int_sp_lam[p] = base_int + np.sum(c * Ip[p], axis=1)
                    for k_idx, (p, q) in enumerate(poly_pairs):
                        dq = 1.0 if q == 0 else D_curr**q
                        if dq != 0.0:
                            poly_ds[k_idx] += dq * int_sp_lam[p]
                R *= exp_b
            if idx < n_ev:
                m = int(marks[idx])
                if n_poly > 0:
                    for k_idx, (p, q) in enumerate(poly_pairs):
                        dq = 1.0 if q == 0 else D_curr**q
                        if dq != 0.0:
                            poly_dN[k_idx, m] += (t_curr**p) * dq
                    if d >= 2:
                        if m == 0:
                            D_curr += 1.0
                        elif m == 1:
                            D_curr -= 1.0
                    else:
                        D_curr += 1.0
                R[:, m] += 1.0
            t_prev = float(t_curr)
        if include_intensity:
            feats.append(int_lam_dN - int_lam2)
        if n_poly > 0:
            feats.append((poly_dN - poly_ds).ravel())
    return np.concatenate(feats)


def hawkes_features(model, paths, degree=1, include_intensity=True, poly_degree=2):
    """Return ``(X, mean)`` of exact zero-mean martingale control variates (vectorised over paths;
    matches _path_martingale_features path by path to rounding)."""
    return hawkes_features_batch(model, paths_to_batch(paths, model.dim, model.T), degree=degree,
                                 include_intensity=include_intensity, poly_degree=poly_degree)


def estimate_hawkes(model, functional: Callable[[dict], float], n_fit=2_000, n_test=2_000,
                    degree=1, include_intensity=True, poly_degree=2, seed=0) -> CVResult:
    """Unbiased control-variate Monte Carlo for E[functional(path)] under a Hawkes process."""
    rng = np.random.default_rng(seed)

    def sample(n):
        batch = simulate_batch(model, n, rng)
        paths = batch_to_paths(batch)
        y = np.array([functional(p) for p in paths], dtype=float)
        X, mean = hawkes_features_batch(model, batch, degree=degree, include_intensity=include_intensity,
                                        poly_degree=poly_degree)
        return y, X, mean

    y_fit, X_fit, mean = sample(n_fit)
    beta = fit_coefficients(y_fit, X_fit, mean)
    y_test, X_test, _ = sample(n_test)
    return apply(y_test, X_test, mean, beta)


# ---------------------------------------------------------------- vectorised (batch) versions
def simulate_batch(model, n_paths: int, rng: np.random.Generator) -> dict:
    """Ogata thinning for ``n_paths`` paths at once (all paths advance together, each on its own
    clock). Returns padded arrays: times (n, K) padded with T, marks (n, K) padded with -1,
    lam_pre (n, K, d) and counts (n,)."""
    d, T = model.dim, model.T
    mu, alpha, beta = model.mu, model.alpha, model.beta
    t = np.zeros(n_paths)
    R = np.zeros((n_paths, d, d))
    active = np.arange(n_paths)
    ev_p, ev_t, ev_m, ev_l = [], [], [], []
    mu_sum = float(mu.sum())
    while active.size:
        Ra = R[active]
        lam_bar = mu_sum + (alpha * Ra).sum(axis=(1, 2))
        dt = rng.exponential(1.0, active.size) / lam_bar
        t_next = t[active] + dt
        keep = t_next < T
        active, dt, Ra, lam_bar, t_next = active[keep], dt[keep], Ra[keep], lam_bar[keep], t_next[keep]
        if not active.size:
            break
        Ra *= np.exp(-beta[None] * dt[:, None, None])
        lam = mu + (alpha * Ra).sum(axis=2)
        lam_sum = lam.sum(axis=1)
        t[active] = t_next
        acc = rng.random(active.size) * lam_bar < lam_sum
        u = rng.random(active.size) * lam_sum
        m = np.minimum((np.cumsum(lam, axis=1) < u[:, None]).sum(axis=1), d - 1)
        a = np.flatnonzero(acc)
        if a.size:
            ev_p.append(active[a]); ev_t.append(t_next[a]); ev_m.append(m[a]); ev_l.append(lam[a])
            Ra[a, :, m[a]] += 1.0
        R[active] = Ra
    if ev_p:
        p = np.concatenate(ev_p); tt = np.concatenate(ev_t); mm = np.concatenate(ev_m); ll = np.concatenate(ev_l)
        order = np.lexsort((tt, p))
        p, tt, mm, ll = p[order], tt[order], mm[order], ll[order]
    else:
        p = np.zeros(0, int); tt = np.zeros(0); mm = np.zeros(0, int); ll = np.zeros((0, d))
    counts = np.bincount(p, minlength=n_paths)
    K = int(counts.max()) if n_paths else 0
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.arange(p.size) - starts[p]
    times = np.full((n_paths, K), T); marks = np.full((n_paths, K), -1); lam_pre = np.zeros((n_paths, K, d))
    times[p, pos] = tt; marks[p, pos] = mm; lam_pre[p, pos] = ll
    return {"times": times, "marks": marks, "lam_pre": lam_pre, "counts": counts, "T": T, "dim": d}


def batch_to_paths(batch: dict) -> list[dict]:
    d, T = batch["dim"], batch["T"]
    return [{"times": batch["times"][i, :c].copy(), "marks": batch["marks"][i, :c].copy(),
             "lam_pre": batch["lam_pre"][i, :c].copy(), "T": T, "dim": d}
            for i, c in enumerate(batch["counts"])]


def paths_to_batch(paths: list[dict], d: int, T: float) -> dict:
    counts = np.array([len(p["times"]) for p in paths], dtype=int)
    n, K = len(paths), (int(counts.max()) if paths else 0)
    times = np.full((n, K), T); marks = np.full((n, K), -1); lam_pre = np.zeros((n, K, d))
    for i, p in enumerate(paths):
        c = counts[i]
        times[i, :c] = p["times"]; marks[i, :c] = p["marks"]; lam_pre[i, :c] = np.asarray(p["lam_pre"]).reshape(-1, d)
    return {"times": times, "marks": marks, "lam_pre": lam_pre, "counts": counts, "T": T, "dim": d}


def _int_sp_exp_batch(t0, t1, beta, max_p):
    """Batched _int_sp_exp: t0, t1 shape (n,), beta (d, d) -> array (max_p+1, n, d, d)."""
    dt = (t1 - t0)[:, None, None]
    bdt = beta[None] * dt
    small = bdt < 1e-3
    exp_bdt = np.exp(-bdt)
    J = np.empty((max_p + 1,) + bdt.shape)
    J[0] = np.where(small, dt * (1.0 - bdt / 2.0 + bdt**2 / 6.0 - bdt**3 / 24.0 + bdt**4 / 120.0),
                    -np.expm1(-bdt) / beta[None])
    dt_pow = dt
    for k in range(1, max_p + 1):
        dt_pow_next = dt_pow * dt
        taylor = dt_pow_next * (1.0 / (k + 1) - bdt / (k + 2) + bdt**2 / (2.0 * (k + 3))
                                - bdt**3 / (6.0 * (k + 4)) + bdt**4 / (24.0 * (k + 5)))
        J[k] = np.where(small, taylor, (k * J[k - 1] - dt_pow * exp_bdt) / beta[None])
        dt_pow = dt_pow_next
    Ip = np.empty_like(J)
    Ip[0] = J[0]
    t0b = t0[:, None, None]
    for p in range(1, max_p + 1):
        acc = J[p].copy()
        for k in range(p):
            acc += comb(p, k) * t0b ** (p - k) * J[k]
        Ip[p] = acc
    return Ip


def hawkes_features_batch(model, batch, degree=1, include_intensity=True, poly_degree=2):
    """Vectorised _path_martingale_features over all paths of a padded batch. Same features,
    same order; returns (X, mean)."""
    d, T = model.dim, model.T
    mu, alpha, beta = model.mu, model.alpha, model.beta
    times, marks, lam_pre = batch["times"], batch["marks"], batch["lam_pre"]
    n, K = marks.shape
    valid = marks >= 0
    mk = np.where(valid, marks, 0)
    onehot = (mk[..., None] == np.arange(d)) & valid[..., None]          # (n, K, d)

    N_T = onehot.sum(axis=1).astype(float)
    A = alpha.T[mk]; B = beta.T[mk]                                      # (n, K, d): [i] = alpha[i, m]
    exp_end = np.exp(-B * (T - times)[..., None])
    v = valid[..., None]
    Lam_0 = mu * T + np.sum(v * (A / B) * (1.0 - exp_end), axis=1)
    feats = [N_T - Lam_0]
    if degree >= 1:
        inv_b = 1.0 / B
        int_s = (times[..., None] * inv_b + inv_b**2) - exp_end * (T * inv_b + inv_b**2)
        Lam_1 = 0.5 * mu * T**2 + np.sum(v * A * int_s, axis=1)
        sum_t = np.sum(onehot * times[..., None], axis=1)
        feats.append(sum_t - Lam_1)

    poly_pairs = _poly_monomials(poly_degree, degree) if poly_degree > 0 else []
    n_poly = len(poly_pairs)
    if include_intensity or n_poly > 0:
        if include_intensity:
            int_lam_dN = np.sum(onehot * lam_pre, axis=1)
            int_lam2 = np.zeros((n, d))
            b_sum = beta[:, :, None] + beta[:, None, :]
        if n_poly > 0:
            max_p = max(p for p, _ in poly_pairs)
            poly_dN = np.zeros((n, n_poly, d)); poly_ds = np.zeros((n, n_poly, d))
            D = np.zeros(n)
        R = np.zeros((n, d, d))
        t_prev = np.zeros(n)
        rows = np.arange(n)
        for k in range(K + 1):
            t_curr = times[:, k] if k < K else np.full(n, T)
            dt = t_curr - t_prev
            c = alpha * R
            exp_b = np.exp(-beta[None] * dt[:, None, None])
            if include_intensity:
                int_lam2 += mu**2 * dt[:, None]
                int_lam2 += 2.0 * mu * np.sum(c * (1.0 - exp_b) / beta, axis=2)
                c_prod = c[:, :, :, None] * c[:, :, None, :]
                int_lam2 += np.sum(c_prod * (1.0 - np.exp(-b_sum[None] * dt[:, None, None, None])) / b_sum,
                                   axis=(2, 3))
            if n_poly > 0:
                Ip = _int_sp_exp_batch(t_prev, t_curr, beta, max_p)
                for k_idx, (p, q) in enumerate(poly_pairs):
                    isl = mu * ((t_curr ** (p + 1) - t_prev ** (p + 1)) / (p + 1))[:, None] + np.sum(c * Ip[p], axis=2)
                    poly_ds[:, k_idx] += (D**q)[:, None] * isl
            R *= exp_b
            if k < K:
                ev = valid[:, k]
                m = mk[:, k]
                if n_poly > 0:
                    oh = onehot[:, k].astype(float)
                    for k_idx, (p, q) in enumerate(poly_pairs):
                        poly_dN[:, k_idx] += ((t_curr**p) * D**q)[:, None] * oh
                    step = np.where(m == 0, 1.0, np.where(m == 1, -1.0, 0.0)) if d >= 2 else np.ones(n)
                    D = D + step * ev
                r = rows[ev]
                R[r, :, m[ev]] += 1.0
            t_prev = t_curr
        if include_intensity:
            feats.append(int_lam_dN - int_lam2)
        if n_poly > 0:
            feats.append((poly_dN - poly_ds).reshape(n, -1))
    X = np.column_stack(feats)
    return X, np.zeros(X.shape[1])

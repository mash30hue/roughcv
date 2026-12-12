"""Andersen-Broadie dual upper bound for Bermudan/American options.

Given the frozen LSMC exercise policy tau, let C_k = E_k[Z_{tau_{k+1}}] be the value of not
exercising at date k and following the policy afterwards (estimated by inner simulation), and
L_k = Z_k if the policy exercises at k, else C_k. Then

    M_{k+1} - M_k = L_{k+1} - C_k        (since E_k[L_{k+1}] = C_k)

is a martingale (up to inner-simulation noise), and V_0 <= E[max_k (Z_k - M_k)] for any
martingale with M_0 = 0. Inner-simulation noise only pushes the estimate up, so the result is
a valid (conservative) upper bound. Z are discounted payoffs.

Needs Markov inner simulation from a state at an exercise date: supported for
Black-Scholes-type models (state S) and roughcv.Heston (state S, V). Rough Heston is
non-Markov in (S, V) and is not supported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DualResult:
    upper: float
    upper_stderr: float
    n_outer: int
    n_inner: int


def _continue_from(model, S, V, k, n_inner, rng):
    """Simulate n_inner continuations of each state (S[i], V[i]) from grid step k to the end.
    Returns S paths of shape (len(S) * n_inner, n_steps - k + 1)."""
    from .heston import Heston
    n = model.n_steps
    dt = model.T / n
    m = n - k
    S0 = np.repeat(S, n_inner)
    if isinstance(model, Heston):
        V0 = np.repeat(V, n_inner)
        N = S0.size
        dW = rng.standard_normal((N, m, 2)) * np.sqrt(dt)
        dB = model.rho * dW[:, :, 1] + np.sqrt(1 - model.rho**2) * dW[:, :, 0]
        X = np.empty((N, m + 1)); Vv = np.empty((N, m + 1))
        X[:, 0] = np.log(S0); Vv[:, 0] = V0
        for i in range(m):
            vp = np.maximum(Vv[:, i], 0.0)
            X[:, i + 1] = X[:, i] + (model.r - 0.5 * vp) * dt + np.sqrt(vp) * dB[:, i]
            Vv[:, i + 1] = Vv[:, i] + model.kappa * (model.theta - vp) * dt + model.sigma * np.sqrt(vp) * dW[:, i, 1]
        return np.exp(X)
    if hasattr(model, "sigma") and not hasattr(model, "kappa") and not hasattr(model, "H"):
        z = rng.standard_normal((S0.size, m))
        inc = (model.r - 0.5 * model.sigma**2) * dt + model.sigma * np.sqrt(dt) * z
        logS = np.concatenate([np.zeros((S0.size, 1)), np.cumsum(inc, axis=1)], axis=1)
        return S0[:, None] * np.exp(logS)
    raise NotImplementedError("dual upper bound needs a Markov model (Black-Scholes or Heston)")


def dual_upper_bound(model, payoff_fn, policy, n_outer=1_000, n_inner=200, seed=1, chunk=200_000,
                     lower=None, lower_stderr=0.0):
    """Andersen-Broadie upper bound for the frozen policy ``policy`` (from price_american).

    ``lower`` (the policy's value at time 0, i.e. the LSMC lower-bound price on independent
    paths) is used for E_0[L_{e0}], as in Andersen-Broadie; without it a pilot estimates it."""
    from .american import _basis_matrix
    rng = np.random.default_rng(seed)
    sim = model.simulate(n_outer, rng)
    S, t = sim["S"], np.asarray(sim["t"], dtype=float)
    V = sim.get("V")
    r, ex_idx, coeffs = policy["r"], policy["ex_idx"], policy["coeffs"]
    basis, degree, scale = policy["basis"], policy["degree"], policy["scale"]
    n_ex = len(ex_idx)
    disc = np.exp(-r * t)

    def exercise(m, S_m):
        """Policy decision at exercise date number m for spot S_m (bool array)."""
        imm = payoff_fn(S_m)
        if m == n_ex - 1:
            return imm > 0.0
        beta = coeffs[m]
        out = np.zeros(S_m.shape, dtype=bool)
        if beta is None:
            return out
        itm = imm > 0.0
        if np.any(itm):
            out[itm] = imm[itm] >= _basis_matrix(S_m[itm] / scale, basis, degree) @ beta
        return out

    def continuation(m):
        """C at exercise date m for every outer path: E[Z_tau] with tau >= ex_idx[m+1]."""
        k = ex_idx[m]
        Sk = S[:, k]; Vk = V[:, k] if V is not None else None
        per = max(1, chunk // max(1, n_inner))
        C = np.empty(n_outer)
        for a in range(0, n_outer, per):
            b = min(n_outer, a + per)
            P = _continue_from(model, Sk[a:b], None if Vk is None else Vk[a:b], k, n_inner, rng)
            N = P.shape[0]
            val = np.zeros(N); alive = np.ones(N, dtype=bool); hedge = np.zeros(N)
            for mm in range(m + 1, n_ex):
                j = ex_idx[mm] - k
                Sm = P[:, j]
                ex = alive & exercise(mm, Sm)
                if mm == n_ex - 1:
                    ex = alive.copy()
                val[ex] = disc[ex_idx[mm]] * payoff_fn(Sm[ex])
                hedge[ex] = disc[ex_idx[mm]] * Sm[ex]
                alive &= ~ex
            # inner control variate: the stopped discounted spot is a martingale, so
            # E_k[disc_tau S_tau] = disc_k S_k exactly; per-path regression coefficient.
            y = val.reshape(b - a, n_inner)
            h = hedge.reshape(b - a, n_inner) - (disc[k] * Sk[a:b])[:, None]
            # Cross-fitted coefficient (fit on one half, apply to the other) keeps C unbiased;
            # an in-sample coefficient biases every C by O(1/n_inner), which then accumulates in M.
            half = n_inner // 2

            def _beta(yy, hh):
                hc = hh - hh.mean(axis=1, keepdims=True)
                return (hc * (yy - yy.mean(axis=1, keepdims=True))).sum(axis=1) / np.maximum((hc**2).sum(axis=1), 1e-300)

            bA, bB = _beta(y[:, :half], h[:, :half]), _beta(y[:, half:], h[:, half:])
            adjA = (y[:, :half] - bB[:, None] * h[:, :half]).sum(axis=1)
            adjB = (y[:, half:] - bA[:, None] * h[:, half:]).sum(axis=1)
            C[a:b] = (adjA + adjB) / n_inner
        return C

    Z = np.stack([disc[ex_idx[m]] * payoff_fn(S[:, ex_idx[m]]) for m in range(n_ex)], axis=1)
    EX = np.stack([exercise(m, S[:, ex_idx[m]]) for m in range(n_ex)], axis=1)
    C = np.zeros((n_outer, n_ex))
    for m in range(n_ex - 1):
        C[:, m] = continuation(m)
    L = np.where(EX, Z, C)
    L[:, -1] = Z[:, -1]
    # Value at time 0 of following the policy from the first exercise date: E_0[L_{e0}],
    # estimated without bias by the outer mean of L_{e0} on an independent pilot.
    def _pilot_c0():
        nonlocal S, V
        pilot = model.simulate(n_outer, rng)
        k0 = ex_idx[0]
        S0p = pilot["S"][:, k0]
        ex0 = exercise(0, S0p)
        L0 = np.where(ex0, disc[k0] * payoff_fn(S0p), 0.0)
        if (~ex0).any() and n_ex > 1:
            S_save, V_save = S, V
            S, V = pilot["S"], pilot.get("V")
            L0[~ex0] = continuation(0)[~ex0]
            S, V = S_save, V_save
        return float(L0.mean()), float(L0.std(ddof=1) / np.sqrt(n_outer))

    # M_{e0} = L_{e0} - c0 with c0 = E_0[L_{e0}], so max_k (Z_k - M_k) = c0 + max_k (Z_k - M'_k).
    if lower is not None:
        c0, c0_se = float(lower), float(lower_stderr)
    else:
        c0, c0_se = _pilot_c0()
    M = np.zeros((n_outer, n_ex))
    M[:, 0] = L[:, 0]
    for m in range(1, n_ex):
        M[:, m] = M[:, m - 1] + L[:, m] - C[:, m - 1]
    D = np.max(Z - M, axis=1)
    se = float(np.sqrt(D.var(ddof=1) / n_outer + c0_se**2))
    return DualResult(upper=c0 + float(D.mean()), upper_stderr=se, n_outer=n_outer, n_inner=n_inner)


"""Audit the instant rough Bergomi model against exact Monte Carlo at given parameters.

Runs the same simulation scheme the surrogate was trained on (hybrid-scheme kernel weights, 256 steps,
conditional / mixing Monte Carlo given the vol driver, martingale control variate, antithetic paths) for one
maturity and the requested strikes, and compares implied vols with the surrogate's prediction and band.
Use it when a result matters or when the request is near the edge of the trained range."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import ndtr

from .models import RoughBergomi

SCHEME_ALLOWANCE = 0.001   # 0.1 vol pt


def _bs_call(F, K, s):
    s = np.maximum(s, 1e-12)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    return F * ndtr(d1) - K * ndtr(d1 - s)


def _total_vol(price, k):
    K = np.exp(k)
    lo, hi = np.full_like(price, 1e-6), np.full_like(price, 6.0)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        c = _bs_call(1.0, K, mid)
        p = np.where(k < 0, c - 1.0 + K, c)
        up = p < price
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def mc_smile(H, eta, rho, xi, T, moneyness, n_paths=20_000, n_steps=256, seed=0):
    """Implied vols (and standard errors) at forward moneyness K/F by conditional Monte Carlo.

    xi is a number (flat forward variance) or a function t -> xi0(t) (forward-variance curve)."""
    m = RoughBergomi(H=H, eta=eta, rho=rho, xi=float(xi(0.0)) if callable(xi) else xi, T=T, n_steps=n_steps)
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    n, dt = n_steps, T / n_steps
    e = rng.standard_normal((half, n))
    e = np.concatenate([e, -e])
    dW = e * math.sqrt(dt)
    w = m._kernel_weights().copy()
    Y = np.zeros((n_paths, n))
    for i in range(n):                                   # Y_i = sum_j w_{i-j} dW_j, as in training
        Y[:, i] = dW[:, : i + 1] @ w[: i + 1][::-1]
    varY = (w ** 2).cumsum() * dt
    if callable(xi):                                     # forward-variance curve xi0(t), exact in this scheme
        xg = np.array([float(xi(i * dt)) for i in range(n)])
    else:
        xg = np.full(n, float(xi))
    V = np.concatenate([np.full((n_paths, 1), xg[0]),
                        xg[1:] * np.exp(eta * Y[:, :-1] - 0.5 * eta ** 2 * varY[:-1])], axis=1)
    A = (np.sqrt(V) * dW).sum(1)
    Q = (V * dt).sum(1)
    S1 = np.exp(rho * A - 0.5 * rho ** 2 * Q)
    s = np.sqrt((1 - rho ** 2) * Q)
    k = np.log(np.asarray(moneyness, dtype=float))
    K = np.exp(k)
    c = _bs_call(S1[:, None], K[None, :], s[:, None])
    pay = np.where(k[None, :] < 0, c - S1[:, None] + K[None, :], c)
    x = S1 - 1.0
    beta = (pay * x[:, None]).mean(0) / max(np.mean(x * x), 1e-300)
    adj = pay - beta * x[:, None]
    pm = 0.5 * (adj[:half] + adj[half:])
    p, sp = pm.mean(0), pm.std(0, ddof=1) / math.sqrt(half)
    tv = _total_vol(p, k)
    vega = np.exp(-0.5 * ((-k / tv) + 0.5 * tv) ** 2) / math.sqrt(2 * math.pi)
    return tv / math.sqrt(T), sp / np.maximum(vega, 1e-300) / math.sqrt(T)


def mc_smile_curve(H, eta, rho, xi_fn, T, moneyness, n_paths=20_000, n_steps=256, seed=0):
    """mc_smile with a forward-variance curve xi_fn(t); V_t = xi0(t) exp(eta Y_t - eta^2 Var Y_t / 2)."""
    return mc_smile(H, eta, rho, xi_fn, T, moneyness, n_paths=n_paths, n_steps=n_steps, seed=seed)


def audit(sg, H, eta, rho, xi, T, strikes, S0=1.0, r=0.0, n_paths=20_000):
    t0 = time.perf_counter()
    K = np.atleast_1d(np.asarray(strikes, dtype=float))
    F = S0 * math.exp(r * T)
    pred = sg.price(H, eta, rho, xi, T, K, S0=S0, r=r)
    iv_mc, se = mc_smile(H, eta, rho, xi, T, K / F, n_paths=n_paths)
    diff = pred["iv"] - iv_mc
    half = 0.5 * (pred["iv_high"] - pred["iv_low"])
    # training labels used 256 steps over each set's own horizon, so their time step varies; the resulting
    # discretisation spread (~0.1 vol pt, measured 256 vs 1024 steps) is allowed for explicitly
    tol = np.sqrt(half ** 2 + (1.96 * se) ** 2 + SCHEME_ALLOWANCE ** 2)
    ok = np.abs(diff) <= tol
    return {"strikes": K.tolist(), "iv_model": pred["iv"].tolist(), "iv_mc": iv_mc.tolist(), "mc_stderr": se.tolist(),
            "diff_vol_pts": (100 * diff).tolist(), "within_band": ok.tolist(),
            "verdict": "pass" if ok.all() else f"{int((~ok).sum())} of {len(K)} strikes outside model band + MC error",
            "tolerance_vol_pts": (100 * tol).tolist(), "n_paths": n_paths, "seconds": round(time.perf_counter() - t0, 2)}

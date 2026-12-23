"""Audit the instant rough Bergomi model against exact Monte Carlo at given parameters.

Independent of the training labels: the surrogate was trained on a finer simulation (hybrid scheme with
kappa = 1, 2,048 steps); the audit simulates afresh with the hybrid scheme on 1,024 steps (
conditional / mixing Monte Carlo given the vol driver, martingale control variate, antithetic paths) for one
maturity and the requested strikes, and compares implied vols with the surrogate's prediction and band.
Use it when a result matters or when the request is near the edge of the trained range."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import fft
from scipy.special import ndtr

SCHEME_ALLOWANCE = 0.001   # 0.1 vol pt
CHUNK = 1000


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


def mc_smile(H, eta, rho, xi, T, moneyness, n_paths=20_000, n_steps=1024, seed=0):
    """Implied vols (and standard errors) at forward moneyness K/F by conditional Monte Carlo.

    xi is a number (flat forward variance) or a function t -> xi0(t) (forward-variance curve)."""
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    n, dt = n_steps, T / n_steps
    # hybrid scheme with kappa = 1: the first kernel cell is simulated exactly, jointly with dW
    a, lag = H - 0.5, np.arange(1, n + 1.0)
    w = math.sqrt(2 * H) * (((lag ** (a + 1) - (lag - 1) ** (a + 1)) / (a + 1)) ** (1 / a) * dt) ** a
    cov, var1 = math.sqrt(2 * H) * dt ** (a + 1) / (a + 1), dt ** (2 * H)
    w[0] = cov / dt
    resid = math.sqrt(max(var1 - cov * cov / dt, 0.0))
    varY = var1 + np.concatenate([[0.0], (w[1:] ** 2).cumsum()]) * dt
    # forward variance at the left points: a number, or a curve xi0(t)
    xg = np.array([float(xi(i * dt)) for i in range(n)]) if callable(xi) else np.full(n, float(xi))
    sx, drift = np.sqrt(xg).astype(np.float32), (0.25 * eta ** 2 * varY[:-1]).astype(np.float32)
    m = fft.next_fast_len(2 * n - 1, True)
    fw = fft.rfft(w.astype(np.float32), m)
    A, Q = np.empty(2 * half), np.empty(2 * half)
    for s0 in range(0, half, CHUNK):                     # small chunks keep memory under about 100 MB
        h = min(CHUNK, half - s0)
        # float32 paths: rounding is far below the Monte Carlo error
        dW = rng.standard_normal((h, n), dtype=np.float32) * np.float32(math.sqrt(dt))
        Y = fft.irfft(fft.rfft(dW, m, axis=1) * fw, m, axis=1)[:, :n]
        Y = Y + np.float32(resid) * rng.standard_normal((h, n), dtype=np.float32)
        for off, sg in ((0, 1.0), (half, -1.0)):         # antithetic pair
            rv = np.empty_like(dW)                       # sqrt(V) at the left points
            rv[:, 0] = sx[0]
            rv[:, 1:] = sx[1:] * np.exp(np.float32(0.5 * sg * eta) * Y[:, :-1] - drift)
            A[off + s0:off + s0 + h] = sg * np.einsum("ij,ij->i", rv, dW, dtype=np.float64)
            Q[off + s0:off + s0 + h] = dt * np.einsum("ij,ij->i", rv, rv, dtype=np.float64)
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


def mc_smile_curve(H, eta, rho, xi_fn, T, moneyness, n_paths=20_000, n_steps=1024, seed=0):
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
    # the audit's own time step leaves a small discretisation error (about 0.1 vol pt), allowed for explicitly
    tol = np.sqrt(half ** 2 + (1.96 * se) ** 2 + SCHEME_ALLOWANCE ** 2)
    ok = np.abs(diff) <= tol
    return {"strikes": K.tolist(), "iv_model": pred["iv"].tolist(), "iv_mc": iv_mc.tolist(), "mc_stderr": se.tolist(),
            "diff_vol_pts": (100 * diff).tolist(), "within_band": ok.tolist(),
            "verdict": "pass" if ok.all() else f"{int((~ok).sum())} of {len(K)} strikes outside model band + MC error",
            "tolerance_vol_pts": (100 * tol).tolist(), "n_paths": n_paths, "seconds": round(time.perf_counter() - t0, 2)}

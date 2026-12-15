"""Instant rough Bergomi with a forward-variance curve xi0(t) on [0, T] (numpy runtime).

iv(curve) = iv_flat(xibar) * exp(delta), where xibar = (1/T) int_0^T xi0 (same variance-swap level) and
delta is learnt by a small ensemble from Monte Carlo with 4-bucket curves.  Curve features: orthonormal
DCT contrasts (slope, curvature, cubic) of log(xi_j / xibar) over the 4 buckets (Gemini G20 suggestion),
and delta(x, C) - delta(x, 0) is used, so a flat curve gives the flat model exactly.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np

from .surrogate import Surrogate, _silu, bins, default, scale_inputs

DEFAULT = os.path.join(os.path.dirname(__file__), "data", "rbergomi_curve_surrogate.npz")
N_BUCKETS = 4
_n = np.arange(N_BUCKETS)
DCT = np.array([np.sqrt(2.0 / N_BUCKETS) * np.cos(np.pi * (_n + 0.5) * k / N_BUCKETS) for k in (1, 2, 3)])   # (3, 4)


def contrasts(r):
    """r: (..., 4) bucket ratios xi_j / xibar -> (..., 3) DCT contrasts of centred log r."""
    lr = np.log(np.asarray(r, float))
    lr = lr - lr.mean(-1, keepdims=True)
    return lr @ DCT.T


def buckets_from_curve(xi_fn, T, n_sub=64):
    """Average a curve xi0(t) over the 4 equal buckets of [0, T]; returns (xibar, ratios)."""
    t = (np.arange(N_BUCKETS * n_sub) + 0.5) * T / (N_BUCKETS * n_sub)
    v = np.array([float(xi_fn(s)) for s in t]).reshape(N_BUCKETS, n_sub).mean(1)
    xb = float(v.mean())
    return xb, v / xb


def features(X, C, base: Surrogate):
    return np.column_stack([scale_inputs(X, base.box, scaling=base.scaling), np.asarray(C, np.float32)]).astype(np.float32)


class CurveSurrogate:
    def __init__(self, path=DEFAULT, base: Surrogate | None = None, calibrated=True):
        d = np.load(path)
        self.base = base or default()
        M, L = int(d["members"]), int(d["n_layers"])
        self.layers = [[(d[f"W{e}_{l}"], d[f"b{e}_{l}"]) for l in range(L)] for e in range(M)]
        self.c_max = float(d["c_max"])
        self.eps = float(d["eps"])
        self.q = {lv: np.asarray(d[f"q{lv}"], float) for lv in (68, 95, 99)} if calibrated else {}

    def predict_rows(self, X, C):
        """(mean iv, combined spread) for raw rows (H, eta, rho, xibar, T, z) and contrasts C (n, 3)."""
        m0, s0 = self.base.predict_rows(X)
        S = features(X, C, self.base)
        S0 = S.copy()
        S0[:, 5:] = 0.0
        outs = []
        for net in self.layers:
            # delta(x, C) - delta(x, 0): a flat curve reproduces the flat model exactly
            hh = []
            for h in (S, S0):
                for i, (W, b) in enumerate(net):
                    h = h @ W + b
                    if i < len(net) - 1:
                        h = _silu(h)
                hh.append(h[:, 0].astype(np.float64))
            outs.append(hh[0] - hh[1])
        o = np.stack(outs)
        m = m0 * np.exp(o.mean(0))
        return m, s0 + m * o.std(0)

    def price(self, H, eta, rho, xi_fn, T, strikes, S0=1.0, r=0.0, level=95):
        """xi_fn: number (flat) or function t -> xi0(t) on [0, T]."""
        K = np.atleast_1d(np.asarray(strikes, float))
        F = S0 * math.exp(r * T)
        xb, rr = (float(xi_fn), np.ones(N_BUCKETS)) if not callable(xi_fn) else buckets_from_curve(xi_fn, T)
        z = np.log(K / F) / math.sqrt(xb * T)
        self.base.check(H, eta, rho, xb, T, z)
        C = np.tile(contrasts(rr), (len(K), 1))
        if np.max(np.abs(C)) > self.c_max:
            raise ValueError("forward-variance curve too steep for the instant model "
                             f"(bucket ratios {np.round(rr, 2).tolist()}); use Monte Carlo")
        X = np.column_stack([np.tile([H, eta, rho, xb, T], (len(K), 1)), z])
        m, s = self.predict_rows(X, C)
        half = self.q[level][bins(X, self.base.z_bins)] * (s + self.eps)
        return {"strikes": K, "iv": m, "iv_low": np.maximum(m - half, 1e-6), "iv_high": m + half,
                "xibar": xb, "bucket_ratios": rr.tolist(), "level": level}


@lru_cache(maxsize=1)
def default_curve() -> CurveSurrogate:
    return CurveSurrogate()

"""Instant rough Bergomi pricing from a trained neural surrogate (numpy only).

The network maps (H, eta, rho, xi, T, z) to the Black implied vol, where
z = log(K/F) / sqrt(xi T).  It was trained on roughcv Monte Carlo labels
(conditional MC + control variate, 20k antithetic paths, dt = 1/160).

Error bars are Mondrian split-conformal: on held-out parameter vectors,
|iv - mean| <= q_level[bin] * (ensemble std + eps) for at least `level` of
cases within each of 6 bins (3 moneyness x 2 Hurst ranges), with the
finite-sample correction counted in parameter vectors, not rows.
They are measured against Monte Carlo labels, so they cover the surrogate's
error relative to roughcv's Monte Carlo engine; for an independent check call
the Monte Carlo endpoint.  Inputs outside the training box are refused.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

DEFAULT = os.path.join(os.path.dirname(__file__), "data", "rbergomi_surrogate.npz")
# Exact scaling of rough Bergomi with flat xi (suggested by Gemini in design review):
# with t = uT, V_{uT}/xi = exp(eta T^H Y_u - eta^2 T^{2H} u^{2H}/2) and log(S_T/F) depends on
# (xi, T) only through xi T.  So iv / sqrt(xi) is a function of 5 inputs:
# (H, eta T^H, rho, xi T, z).  The network learns log(iv / sqrt(xi)) on those.
LOG_ETA_T = (math.log(0.17), math.log(4.2))
LOG_V0 = (math.log(0.001), math.log(0.33))
Z_BINS = (-1.5, 1.2)       # Mondrian conformal bins in z (deep OTM put | middle | OTM call)
H_BIN = 0.12               # ... crossed with small / larger H


def scale_inputs(X: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Raw rows (H, eta, rho, xi, T, z) -> 5 network inputs, roughly in [-1, 1]."""
    X = np.asarray(X, dtype=np.float64)
    H, eta, rho, xi, T, z = X.T
    (hlo, hhi), (rlo, rhi) = box[0], box[2]
    u = lambda v, lo, hi: 2.0 * (v - lo) / (hi - lo) - 1.0
    return np.column_stack([u(H, hlo, hhi), u(np.log(eta * T ** H), *LOG_ETA_T), u(rho, rlo, rhi),
                            u(np.log(xi * T), *LOG_V0), (z + 0.25) / 2.25]).astype(np.float32)


def bins(X) -> np.ndarray:
    """Mondrian bin index 0..5 for raw rows."""
    X = np.asarray(X)
    return np.digitize(X[:, 5], Z_BINS) + 3 * (X[:, 0] >= H_BIN)


def _silu(x):
    return x / (1.0 + np.exp(-x))


class Surrogate:
    def __init__(self, path: str = DEFAULT, calibrated: bool = True):
        d = np.load(path)
        self.box = d["box"].astype(np.float64)
        self.t_range, self.z_range = d["t_range"], d["z_range"]
        self.eps = float(d["eps"])
        M, L = int(d["members"]), int(d["n_layers"])
        self.layers = [[(d[f"W{e}_{l}"], d[f"b{e}_{l}"]) for l in range(L)] for e in range(M)]
        self.q = {lv: np.asarray(d[f"q{lv}"], dtype=float) for lv in (68, 95, 99)} if calibrated else {}

    def predict_rows(self, X):
        """(mean iv, ensemble std) for raw rows (H, eta, rho, xi, T, z)."""
        S = scale_inputs(X, self.box)
        outs = []
        for net in self.layers:
            h = S
            for i, (W, b) in enumerate(net):
                h = h @ W + b
                if i < len(net) - 1:
                    h = _silu(h)
            outs.append(np.sqrt(np.asarray(X, dtype=float)[:, 3]) * np.exp(h[:, 0].astype(np.float64)))
        o = np.stack(outs)
        return o.mean(0), o.std(0)

    def half_width(self, X, s, level=95):
        """Conformal half-width in vol: q[bin] * (ensemble std + eps)."""
        return self.q[level][bins(X)] * (s + self.eps)

    def check(self, H, eta, rho, xi, T, z):
        names = ("H", "eta", "rho", "xi")
        for n, v, (lo, hi) in zip(names, (H, eta, rho, xi), self.box):
            if not lo <= v <= hi:
                raise ValueError(f"{n}={v} outside the surrogate's range [{lo:g}, {hi:g}]; use Monte Carlo")
        if not self.t_range[0] <= T <= self.t_range[1]:
            raise ValueError(f"T={T} outside [{self.t_range[0]:g}, {self.t_range[1]:g}]; use Monte Carlo")
        z = np.atleast_1d(z)
        bad = (z < self.z_range[0]) | (z > self.z_range[1])
        if bad.any():
            raise ValueError(f"strike too far from the money for the surrogate (|log(K/F)| must be within "
                             f"[{self.z_range[0]:g}, {self.z_range[1]:g}] x sqrt(xi T)); use Monte Carlo")

    def price(self, H, eta, rho, xi, T, strikes, S0=1.0, r=0.0, kind="call", level=95):
        """Prices, implied vols and conformal bands for a strip of strikes."""
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        F = S0 * math.exp(r * T)
        z = np.log(K / F) / math.sqrt(xi * T)
        self.check(H, eta, rho, xi, T, z)
        X = np.column_stack([np.tile([H, eta, rho, xi, T], (len(K), 1)), z])
        m, s = self.predict_rows(X)
        half = self.half_width(X, s, level)
        lo_iv, hi_iv = np.maximum(m - half, 1e-6), m + half
        df = math.exp(-r * T)

        def black(iv):
            v = iv * math.sqrt(T)
            d1 = (np.log(F / K) + 0.5 * v * v) / v
            c = F * ndtr(d1) - K * ndtr(d1 - v)
            return df * (c if kind == "call" else c - F + K)
        # price is increasing in vol, so the iv band maps to a price band
        return {"strikes": K, "iv": m, "iv_low": lo_iv, "iv_high": hi_iv, "price": black(m),
                "price_low": black(lo_iv), "price_high": black(hi_iv), "level": level}


@lru_cache(maxsize=1)
def default() -> Surrogate:
    return Surrogate()

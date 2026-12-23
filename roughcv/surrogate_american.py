"""Instant American puts under rough Bergomi: European put from the instant model plus an AI
early-exercise premium (EEP) trained by surrogate/train_american.py on Longstaff-Schwartz labels
(50 exercise dates, spot-only regression, so the labels are a lower bound for the American price).

EEP = y * K * (1 - exp(-r T)) with y in [0, 1]; this upper bound on the premium is model-free.
The 95% band adds the European band and the EEP conformal band (conservative)."""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np

from . import surrogate as _euro

DEFAULT = os.path.join(os.path.dirname(__file__), "data", "american_surrogate.npz")


def _silu(x):
    return x / (1.0 + np.exp(-x))


class AmericanSurrogate:
    NAMES = ("H", "eta", "rho", "xi", "r")

    def __init__(self, path: str = DEFAULT):
        d = np.load(path)
        self.lo, self.hi, self.logs = d["lo"], d["hi"], d["logs"].astype(bool)
        self.q, self.z_bins, self.eps = d["q"], d["z_bins"], float(d["eps"])
        self.box, self.t_range, self.z_range = d["box"], d["t_range"], d["z_range"]
        self.nets = [[(d[f"W{e}_{l}"].astype(np.float64), d[f"b{e}_{l}"].astype(np.float64))
                      for l in range(int(d["n_layers"]))] for e in range(int(d["members"]))]

    def check(self, H, eta, rho, xi, T, r, z):
        for name, v, (lo, hi) in zip(self.NAMES, (H, eta, rho, xi, r), self.box):
            if not (lo <= v <= hi):
                raise ValueError(f"{name}={v} outside the American model's range [{lo:g}, {hi:g}]")
        if not (self.t_range[0] <= T <= self.t_range[1]):
            raise ValueError(f"T={T} outside the model's range [{self.t_range[0]:.4f}, {self.t_range[1]:g}]")
        if np.any(z < self.z_range[0]) or np.any(z > self.z_range[1]):
            raise ValueError("strike too far from the money for this maturity "
                             "(|log(K/F)| / sqrt(xi T) beyond 3)")

    def _forward(self, X):
        G = X.copy()
        G[:, self.logs] = np.log(G[:, self.logs])
        x0 = 2.0 * (G - self.lo) / (self.hi - self.lo) - 1.0
        outs = []
        for layers in self.nets:
            x = x0
            for i, (W, b) in enumerate(layers):
                x = x @ W + b
                if i < len(layers) - 1:
                    x = _silu(x)
            outs.append(np.clip(x[:, 0], 0.0, 1.0))
        P = np.stack(outs)
        return P.mean(0), P.std(0)

    def price(self, H, eta, rho, xi, T, strikes, S0=1.0, r=0.05):
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        F = S0 * math.exp(r * T)
        z = np.log(K / F) / math.sqrt(xi * T)
        self.check(H, eta, rho, xi, T, r, z)
        eu = _euro.default().price(H, eta, rho, xi, T, K, S0=S0, r=r, kind="put")
        # the network was trained with S0 = 1; the premium scales with S0 at fixed K / S0
        X = np.column_stack([np.tile([H, eta, rho, xi, T, r], (len(K), 1)), z])
        m, s = self._forward(X)
        unit = K * (1.0 - math.exp(-r * T))
        half = self.q[np.digitize(z, self.z_bins)] * (s + self.eps)
        eep = m * unit
        eep_lo, eep_hi = np.clip(m - half, 0, 1) * unit, np.clip(m + half, 0, 1) * unit
        intrinsic = np.maximum(K - S0, 0.0)
        amer = np.maximum(eu["price"] + eep, intrinsic)
        return {"strikes": K, "american_put": amer,
                "american_low": np.maximum(eu["price_low"] + eep_lo, intrinsic),
                "american_high": np.maximum(eu["price_high"] + eep_hi, intrinsic),
                "european_put": eu["price"], "early_exercise_premium": amer - eu["price"],
                "premium_low": eep_lo, "premium_high": eep_hi, "iv_european": eu["iv"], "level": 95}


@lru_cache(maxsize=1)
def default() -> AmericanSurrogate:
    return AmericanSurrogate()

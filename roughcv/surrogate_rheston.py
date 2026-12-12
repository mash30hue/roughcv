"""Instant rough Heston implied vols: numpy runtime for the surrogate trained by surrogate/train_rheston.py.

Labels were semi-closed-form prices (roughcv.rough_heston_cf), so the conformal band measures the network's
own error. Inputs use the exact time scaling of rough Heston (see surrogate/gen_rheston.py)."""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from .rough_heston import RoughHeston

DEFAULT = os.path.join(os.path.dirname(__file__), "data", "rheston_surrogate.npz")


def _silu(x):
    return x / (1.0 + np.exp(-x))


class RoughHestonSurrogate:
    def __init__(self, path: str = DEFAULT):
        d = np.load(path)
        self.lo, self.hi, self.logs = d["lo"], d["hi"], d["logs"].astype(bool)
        self.q, self.z_bins, self.eps = d["q"], d["z_bins"], float(d["eps"])
        self.box, self.t_range, self.z_range = d["box"], d["t_range"], d["z_range"]
        self.nets = [[(d[f"W{e}_{l}"].astype(np.float64), d[f"b{e}_{l}"].astype(np.float64))
                      for l in range(int(d["n_layers"]))] for e in range(int(d["members"]))]

    NAMES = ("H", "lam", "theta", "nu", "rho", "V0")

    def check(self, p, T, z):
        for name, v, (lo, hi) in zip(self.NAMES, p, self.box):
            if not (lo <= v <= hi):
                raise ValueError(f"{name}={v} outside the model's range [{lo:g}, {hi:g}]")
        if not (self.t_range[0] <= T <= self.t_range[1]):
            raise ValueError(f"T={T} outside the model's range [{self.t_range[0]:.4f}, {self.t_range[1]:g}]")
        if np.any(z < self.z_range[0]) or np.any(z > self.z_range[1]):
            raise ValueError("strike too far from the money for this maturity (|log(K/F)| / sqrt(total var) beyond the trained range)")

    @staticmethod
    def scaled(H, lam, theta, nu, rho, V0, T):
        return H, lam * T ** (H + 0.5), theta * T, nu * T ** (H + 0.5), rho, V0 * T

    @staticmethod
    def total_var(H, lam, theta, V0, n=256):
        t = np.linspace(0.0, 1.0, n + 1)
        m = RoughHeston(H=H, lam=lam, theta=theta, nu=0.1, rho=0.0, V0=V0, T=1.0).mean_variance(t, n_fine=n)
        return float(np.trapezoid(m, t))

    def _forward(self, F):
        G = F.copy()
        G[:, self.logs] = np.log(G[:, self.logs])
        x0 = 2.0 * (G - self.lo) / (self.hi - self.lo) - 1.0
        outs = []
        for layers in self.nets:
            x = x0
            for i, (W, b) in enumerate(layers):
                x = x @ W + b
                if i < len(layers) - 1:
                    x = _silu(x)
            outs.append(x[:, 0])
        P = np.stack(outs)
        return P.mean(0), P.std(0)

    def price(self, H, lam, theta, nu, rho, V0, T, strikes, S0=1.0, r=0.0, kind="call"):
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        F = S0 * math.exp(r * T)
        sp = self.scaled(H, lam, theta, nu, rho, V0, T)
        w = self.total_var(sp[0], sp[1], sp[2], sp[5])
        z = np.log(K / F) / math.sqrt(w)
        self.check((H, lam, theta, nu, rho, V0), T, z)
        X = np.column_stack([np.tile(sp, (len(K), 1)), z])
        m, s = self._forward(X)
        ratio = np.exp(m)
        iv = ratio * math.sqrt(w / T)
        half = self.q[np.digitize(z, self.z_bins)] * iv * (s + self.eps)
        lo_iv, hi_iv = np.maximum(iv - half, 1e-6), iv + half
        df = math.exp(-r * T)

        def black(v_):
            v = v_ * math.sqrt(T)
            d1 = (np.log(F / K) + 0.5 * v * v) / v
            c = F * ndtr(d1) - K * ndtr(d1 - v)
            return df * (c if kind == "call" else c - F + K)
        return {"strikes": K, "iv": iv, "iv_low": lo_iv, "iv_high": hi_iv, "price": black(iv),
                "price_low": black(lo_iv), "price_high": black(hi_iv), "level": 95}


@lru_cache(maxsize=1)
def default() -> RoughHestonSurrogate:
    return RoughHestonSurrogate()

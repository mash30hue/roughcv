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


DEFAULT_SCALING = {"eta": LOG_ETA_T, "v": LOG_V0, "z": (-2.5, 2.0)}   # v1/v2 models


def scale_inputs(X: np.ndarray, box: np.ndarray, dtype=np.float32, scaling=None) -> np.ndarray:
    """Raw rows (H, eta, rho, xi, T, z) -> 5 network inputs, roughly in [-1, 1].
    ``scaling`` holds the (lo, hi) ranges of log(eta T^H), log(xi T) and z (stored with each model)."""
    sc = scaling or DEFAULT_SCALING
    X = np.asarray(X, dtype=np.float64)
    H, eta, rho, xi, T, z = X.T
    (hlo, hhi), (rlo, rhi) = box[0], box[2]
    u = lambda v, lo, hi: 2.0 * (v - lo) / (hi - lo) - 1.0
    return np.column_stack([u(H, hlo, hhi), u(np.log(eta * T ** H), *sc["eta"]), u(rho, rlo, rhi),
                            u(np.log(xi * T), *sc["v"]), u(z, *sc["z"])]).astype(dtype)


def bins(X, z_bins=Z_BINS) -> np.ndarray:
    """Mondrian bin index 0..5 for raw rows."""
    X = np.asarray(X)
    return np.digitize(X[:, 5], z_bins) + 3 * (X[:, 0] >= H_BIN)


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
        self._layers64 = [[(W.astype(np.float64), b.astype(np.float64)) for W, b in net] for net in self.layers]
        self.q = {lv: np.asarray(d[f"q{lv}"], dtype=float) for lv in (68, 95, 99)} if calibrated else {}
        self.scaling = ({k: tuple(float(v) for v in d[f"scale_{k}"]) for k in ("eta", "v", "z")}
                        if "scale_eta" in d.files else DEFAULT_SCALING)
        self.z_bins = tuple(float(v) for v in d["z_bins"]) if "z_bins" in d.files else Z_BINS
        self.version = str(d["version"]) if "version" in d.files else "v2"

    def predict_members(self, X):
        """Implied vol of each ensemble member, shape (members, n), for raw rows (H, eta, rho, xi, T, z)."""
        S = scale_inputs(X, self.box, scaling=self.scaling)
        outs = []
        for net in self.layers:
            h = S
            for i, (W, b) in enumerate(net):
                h = h @ W + b
                if i < len(net) - 1:
                    h = _silu(h)
            outs.append(np.sqrt(np.asarray(X, dtype=float)[:, 3]) * np.exp(h[:, 0].astype(np.float64)))
        return np.stack(outs)

    def predict_rows(self, X):
        """(mean iv, ensemble std) for raw rows (H, eta, rho, xi, T, z)."""
        o = self.predict_members(X)
        return o.mean(0), o.std(0)

    def predict_grad(self, X):
        """(mean iv, ensemble std, d mean-iv / d raw inputs) for raw rows (H, eta, rho, xi, T, z).

        Exact backpropagation through each network in float64 (no finite differences).
        The gradient has shape (n, 6): columns H, eta, rho, xi, T, z, each partial taken
        with the other five raw inputs held fixed."""
        X = np.asarray(X, dtype=np.float64)
        H, eta, rho, xi, T, z = X.T
        S = scale_inputs(X, self.box, np.float64, self.scaling)
        n = len(X)
        (hlo, hhi), (rlo, rhi) = self.box[0], self.box[2]
        c0, c2 = 2.0 / (hhi - hlo), 2.0 / (rhi - rlo)
        c1 = 2.0 / (self.scaling["eta"][1] - self.scaling["eta"][0])
        c3 = 2.0 / (self.scaling["v"][1] - self.scaling["v"][0])
        # J[i, a, b] = d scaled_a / d raw_b
        J = np.zeros((n, 5, 6))
        J[:, 0, 0] = c0
        J[:, 1, 0], J[:, 1, 1], J[:, 1, 4] = c1 * np.log(T), c1 / eta, c1 * H / T
        J[:, 2, 2] = c2
        J[:, 3, 3], J[:, 3, 4] = c3 / xi, c3 / T
        J[:, 4, 5] = 2.0 / (self.scaling["z"][1] - self.scaling["z"][0])
        ivs, grads = [], []
        for net in self._layers64:
            h, slopes = S, []
            for i, (W, b) in enumerate(net):
                a = h @ W + b
                if i < len(net) - 1:
                    sg = 1.0 / (1.0 + np.exp(-a))
                    h = a * sg
                    slopes.append(sg * (1.0 + a * (1.0 - sg)))
                else:
                    h = a
            out = h[:, 0]
            g = np.broadcast_to(net[-1][0][:, 0], (n, len(net[-1][0])))      # reverse mode: d out / d layer input
            for (W, _), sl in zip(net[-2::-1], slopes[::-1]):
                g = (g * sl) @ W.T
            iv = np.sqrt(xi) * np.exp(out)
            dout = np.einsum("na,nab->nb", g, J)        # d out / d raw
            d_iv = iv[:, None] * dout
            d_iv[:, 3] += iv / (2.0 * xi)                          # iv = sqrt(xi) exp(out)
            ivs.append(iv)
            grads.append(d_iv)
        o = np.stack(ivs)
        return o.mean(0), o.std(0), np.mean(grads, axis=0)

    def greeks(self, H, eta, rho, xi, T, strikes, S0=1.0, r=0.0, kind="call"):
        """Price sensitivities of the surrogate price, smile-consistent.

        Spot moves with the model parameters held fixed, so the smile moves with the
        forward (sticky moneyness) and delta includes the skew term.  Model-parameter
        Greeks are partials at fixed strike, spot and the other parameters.
        Returns per-strike arrays: delta, gamma, vega_xi (dP/dxi), dP_dH, dP_deta,
        dP_drho, theta (-dP/dT, per year), and the smile slope d iv / d log K."""
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        sq = math.sqrt(xi * T)
        F = S0 * math.exp(r * T)
        z = np.log(K / F) / sq
        self.check(H, eta, rho, xi, T, z)
        df = math.exp(-r * T)

        def core(S0_):
            F_ = S0_ * math.exp(r * T)
            z_ = np.log(K / F_) / sq
            X = np.column_stack([np.tile([H, eta, rho, xi, T], (len(K), 1)), z_])
            iv, _, g = self.predict_grad(X)
            v = iv * math.sqrt(T)
            d1 = (np.log(F_ / K) + 0.5 * v * v) / v
            pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
            vega = df * F_ * pdf * math.sqrt(T)                     # dP/d iv (same for put)
            div_dS = g[:, 5] * (-1.0 / (S0_ * sq))                  # through z
            delta = ndtr(d1) + vega * div_dS
            if kind == "put":
                delta = delta - 1.0
            return iv, g, d1, vega, delta, z_
        iv, g, d1, vega, delta, z = core(S0)
        h = 1e-3 * S0
        gamma = (core(S0 + h)[4] - core(S0 - h)[4]) / (2 * h)
        # total partials at fixed K: z depends on xi and T
        div_dxi = g[:, 3] + g[:, 5] * (-z / (2 * xi))
        div_dT = g[:, 4] + g[:, 5] * (-z / (2 * T) - r / sq)
        v = iv * math.sqrt(T)
        pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        # dP/dT at fixed K, S0: P = e^{-rT} C(F(T), K, v(T)), v = iv sqrt(T)
        C = F * ndtr(d1) - K * ndtr(d1 - v)
        dv_dT = iv / (2 * math.sqrt(T)) + math.sqrt(T) * div_dT
        dP_dT = -r * df * C + df * (ndtr(d1) * r * F + F * pdf * dv_dT)
        if kind == "put":
            dP_dT = dP_dT - r * K * df
        return {"strikes": K, "iv": iv, "delta": delta, "gamma": gamma, "vega_xi": vega * div_dxi,
                "dP_dH": vega * g[:, 0], "dP_deta": vega * g[:, 1], "dP_drho": vega * g[:, 2],
                "theta": -dP_dT, "vega_iv": vega, "skew": g[:, 5] / sq}

    def half_width(self, X, s, level=95):
        """Conformal half-width in vol: q[bin] * (ensemble std + eps)."""
        return self.q[level][bins(X, self.z_bins)] * (s + self.eps)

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

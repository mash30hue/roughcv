"""Model-free forward-variance curves from option smiles (drafted by Gemini, checked by Claude).

In rough Bergomi E[V_t] = xi0(t), so the variance-swap total variance
w(T) = E[int_0^T V dt] = int_0^T xi0(t) dt = 2 int OTM(k) e^{-k} dk is fixed by the smile alone.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import log_ndtr, ndtr

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _otm_exp_neg_k(k, s):
    """OTM(k) e^{-k} for forward-normalised Black prices with total std s (log_ndtr avoids wing overflow)."""
    out = np.zeros_like(k)
    pos = s > 0
    kp, sp = k[pos], s[pos]
    d1 = -kp / sp + 0.5 * sp
    d2 = d1 - sp
    call = np.exp(log_ndtr(d1) - kp) - ndtr(d2)
    put = ndtr(-d2) - np.exp(log_ndtr(-d1) - kp)
    out[pos] = np.maximum(np.where(kp >= 0, call, put), 0.0)
    return out


def varswap_total_variance(k, iv, T, n_grid=2001, wings="linear", _L=None):
    """w(T) from one smile: total variance interpolated linearly in k; wings 'linear' (default) or 'flat'."""
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    if k.ndim != 1 or k.shape != iv.shape or k.size < 3:
        raise ValueError("need >= 3 quotes with matching k and iv")
    if T <= 0 or np.any(np.diff(k) < 0) or np.any(iv < 0):
        raise ValueError("need T > 0, sorted k and non-negative iv")
    v = iv ** 2 * T
    if v.max() == 0:
        return 0.0
    L = _L or 8.0 * math.sqrt(v.max())
    g = np.linspace(-L, L, int(n_grid))
    vg = np.interp(g, k, v)
    if wings == "linear":
        # beyond the quotes total variance grows linearly in |k| with the outermost slope, clipped to
        # Lee's moment-formula bound [0, 2]; flat extrapolation under-states w for skewed smiles
        for side, (a, b) in (("L", (0, 1)), ("R", (-1, -2))):
            sl = abs((v[a] - v[b]) / (k[a] - k[b])) if k[a] != k[b] else 0.0
            sl = min(max(sl if (v[a] > v[b]) else 0.0, 0.0), 2.0)
            m = g < k[0] if side == "L" else g > k[-1]
            vg[m] = v[a] + sl * np.abs(g[m] - k[a])
        L = max(L, 8.0 * math.sqrt(vg.max()))
        g2 = np.linspace(-L, L, int(n_grid))
        if g2[0] < g[0] or g2[-1] > g[-1]:
            return varswap_total_variance(k, iv, T, n_grid, wings, _L=L)
    return float(_trapezoid(2.0 * _otm_exp_neg_k(g, np.sqrt(vg)), g))


def forward_variance_curve(smiles):
    """Piecewise-constant xi0 on the maturities; smiles = [{"T", "k", "iv"}, ...]. Clamps calendar arbitrage."""
    if not smiles:
        raise ValueError("smiles must be non-empty")
    sm = sorted(smiles, key=lambda d: float(d["T"]))
    T = np.array([float(d["T"]) for d in sm])
    if T[0] <= 0 or np.any(np.diff(T) <= 0):
        raise ValueError("maturities must be positive and distinct")
    w, xi, warn = np.empty(len(sm)), np.empty(len(sm)), []
    tp = wp = 0.0
    for i, d in enumerate(sm):
        wi = varswap_total_variance(d["k"], d["iv"], T[i])
        if wi < wp:
            fixed = wp + 1e-8 * (T[i] - tp)
            warn.append(f"calendar arbitrage at T={T[i]:g}: w={wi:.6g} < {wp:.6g}; clamped")
            wi = fixed
        w[i], xi[i] = wi, (wi - wp) / (T[i] - tp)
        tp, wp = T[i], wi
    return {"T": T, "w": w, "xi": xi, "warnings": warn}


def xi_on_grid(curve, t):
    """xi0(t): right-continuous piecewise constant, flat after the last knot."""
    knots, xi = np.asarray(curve["T"], float), np.asarray(curve["xi"], float)
    return xi[np.clip(np.searchsorted(knots, np.asarray(t, float), side="right"), 0, xi.size - 1)]

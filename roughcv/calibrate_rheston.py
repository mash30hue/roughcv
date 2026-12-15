"""Fit rough Heston (H, lam, theta, nu, rho, V0) to option quotes with the instant rough Heston model.

Weighted least squares on implied vols (weight 1 / sqrt(spread^2 + model band^2)), several Sobol starts,
standard errors from the Jacobian. Quotes outside the model's trained range are excluded with a reason."""
from __future__ import annotations

import math
import time

import numpy as np

from .classic import _clean, _fit
from .surrogate_rheston import default as _default


def calibrate_rough_heston(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, default_spread=0.005, starts=6, sg=None):
    t0 = time.perf_counter()
    sg = sg or _default()
    d = _clean(quotes, S0, r, q, forwards, default_spread)
    keep = (d.T >= sg.t_range[0]) & (d.T <= sg.t_range[1])
    reasons = np.where(keep, "", "maturity outside the model's range (1 week to 2 years)").astype(object)
    if keep.sum() < 4:
        raise ValueError("need at least 4 quotes with maturities between 1 week and 2 years")
    T, K, F, iv, sp = d.T[keep], d.K[keep], d.F[keep], d.iv[keep], d.spread[keep]
    groups = [(t, np.where(T == t)[0]) for t in np.unique(T)]
    box = np.asarray(sg.box, dtype=float)
    lo, hi = box[:, 0], box[:, 1]

    def model(x):
        out, band = np.full(len(iv), np.nan), np.zeros(len(iv))
        for t, idx in groups:
            sp_ = sg.scaled(*x, t)
            w = sg.total_var(sp_[0], sp_[1], sp_[2], sp_[5])
            z = np.log(K[idx] / F[idx]) / math.sqrt(w)
            ok = (z >= sg.z_range[0]) & (z <= sg.z_range[1])
            if ok.any():
                X = np.column_stack([np.tile(sp_, (ok.sum(), 1)), z[ok]])
                m, s = sg._forward(X)
                v = np.exp(m) * math.sqrt(w / t)
                out[idx[ok]] = v
                band[idx[ok]] = sg.q[np.digitize(z[ok], sg.z_bins)] * v * (s + sg.eps) / 1.96
        return out, band

    def resid(x):
        m, b = model(x)
        return np.where(np.isfinite(m), (m - iv) / np.sqrt(sp ** 2 + b ** 2), 20.0)

    from scipy.stats import qmc
    u = qmc.Sobol(6, scramble=True, seed=7).random(8)[:starts]
    atm = float(np.median(iv)) ** 2
    x0s = [np.clip(np.array([0.1, 1.0, atm, 0.4, -0.6, atm]), lo, hi)] + list(lo + (hi - lo) * u)
    best, se, chi2r = _fit(resid, x0s, lo, hi, good_enough=0.5 * len(iv))
    m, _ = model(best.x)
    used = np.isfinite(m)
    res = 100.0 * (m - iv)
    names = ("H", "lam", "theta", "nu", "rho", "V0")
    edge = [n for n, v, a, b in zip(names, best.x, lo, hi) if v - a < 1e-3 * (b - a) or b - v < 1e-3 * (b - a)]
    warn = []
    if edge:
        warn.append(f"parameters at the edge of the model's range: {', '.join(edge)}")
    if len(groups) == 1:
        warn.append("one maturity only: H, lam and theta are poorly identified")
    qs, j = [], 0
    for i in range(len(d.T)):
        row = {"T": float(d.T[i]), "K": float(d.K[i]), "iv": float(d.iv[i])}
        if keep[i]:
            if np.isfinite(m[j]):
                row["model_iv"] = float(m[j])
            else:
                row["excluded"] = "strike too far from the money for the model's range"
            j += 1
        else:
            row["excluded"] = reasons[i]
        qs.append(row)
    return {"params": {n: float(v) for n, v in zip(names, best.x)}, "stderr": {n: float(s) for n, s in zip(names, se)},
            "rmse_vol_pts": float(np.sqrt(np.mean(res[used] ** 2))), "max_abs_residual_vol_pts": float(np.max(np.abs(res[used]))),
            "reduced_chi2": float(chi2r), "n_quotes_used": int(used.sum()), "on_edge": edge, "warnings": warn,
            "quotes": qs, "fit_ms": round(1000 * (time.perf_counter() - t0), 1)}

"""Exact fast pricing and calibration for the two models most desks quote: Heston and SABR.

Heston: semi-closed form (little-Heston-trap characteristic function, Lewis 2001 single integral,
Gauss-Legendre quadrature), all strikes of a maturity in one pass. SABR: Hagan et al. (2002)
lognormal implied-vol expansion with fixed beta. Calibration: weighted least squares on implied vols
(weights 1 / bid-ask half-width), several starts, standard errors from the Jacobian.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .calibrate import black_iv, prepare

# ---------------------------------------------------------------- Heston
HESTON_BOX = {"kappa": (0.01, 20.0), "theta": (1e-4, 2.0), "sigma": (0.01, 5.0), "rho": (-0.999, 0.999), "v0": (1e-4, 2.0)}


def heston_cf(u, kappa, theta, sigma, rho, v0, T):
    """E[exp(i u log(F_T/F_0))] under Heston, dV = kappa(theta - V)dt + sigma sqrt(V) dW (little trap)."""
    u = np.asarray(u, dtype=np.complex128)
    beta = kappa - 1j * u * rho * sigma
    d = np.sqrt(beta * beta + sigma * sigma * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = (kappa * theta / sigma ** 2) * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = ((beta - d) / sigma ** 2) * ((1.0 - e) / (1.0 - g * e))
    return np.exp(C + v0 * D)


_GL = np.polynomial.legendre.leggauss(256)
_GL_FAST = np.polynomial.legendre.leggauss(128)   # calibration: 5e-7 relative price error, 2x faster


def heston_call(F, K, T, kappa, theta, sigma, rho, v0, df=1.0, fast=False):
    """Discounted call prices for one maturity and an array of strikes (Lewis formula)."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    s = math.sqrt(max(v0, theta, 1e-4) * T)
    u_max = min(max(40.0 / s, 50.0), 2000.0)
    x, w = _GL_FAST if fast else _GL
    u, w = 0.5 * u_max * (x + 1.0), 0.5 * u_max * w
    phi = heston_cf(u - 0.5j, kappa, theta, sigma, rho, v0, T)
    k = np.log(F / K)[:, None]
    integ = np.real(np.exp(1j * k * u[None, :]) * phi[None, :]) / (u[None, :] ** 2 + 0.25)
    return df * (F - np.sqrt(F * K) / math.pi * (integ @ w))


def heston_iv(F, K, T, kappa, theta, sigma, rho, v0, fast=False):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    c = heston_call(F, K, T, kappa, theta, sigma, rho, v0, fast=fast)
    otm = K < F   # puts below the forward are more accurate in the wing
    p = np.where(otm, c - F + K, c)
    return black_iv(p, F, K, T, 1.0, np.where(otm, "put", "call"))


def heston_iv_jac(F, K, T, kappa, theta, sigma, rho, v0, fast=False):
    """Implied vols and their analytic Jacobian d iv / d(kappa, theta, sigma, rho, v0).

    Differentiates the little-trap characteristic function through the Lewis quadrature (drafted by
    Gemini G21, checked by Claude) and divides by Black vega."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    iv = heston_iv(F, K, T, kappa, theta, sigma, rho, v0, fast=fast)
    s = math.sqrt(max(v0, theta, 1e-4) * T)
    u_max = min(max(40.0 / s, 50.0), 2000.0)
    x, w = _GL_FAST if fast else _GL
    u, w = 0.5 * u_max * (x + 1.0), 0.5 * u_max * w
    z = u - 0.5j
    iz = 1j * z
    z2 = z * z + iz
    s2 = sigma * sigma
    beta = kappa - iz * rho * sigma
    d = np.sqrt(beta * beta + s2 * z2)
    bm, bp = beta - d, beta + d
    g = bm / bp
    e = np.exp(-d * T)
    ome, omg, omge = 1.0 - e, 1.0 - g, 1.0 - g * e
    A = bm * T - 2.0 * np.log(omge / omg)
    B = bm * ome / omge
    phi = np.exp(kappa * theta / s2 * A + v0 * B / s2)

    def dAB(db, dd):
        dbm = db - dd
        dg = 2.0 * (d * db - beta * dd) / (bp * bp)
        de = -T * e * dd
        dA = dbm * T - 2.0 * (dg * ome / (omge * omg) - g * de / omge)
        dB = dbm * ome / omge + bm * (-omg * de + e * ome * dg) / (omge * omge)
        return dA, dB

    dA_k, dB_k = dAB(1.0, beta / d)
    db_s = -iz * rho
    dA_s, dB_s = dAB(db_s, (beta * db_s + sigma * z2) / d)
    db_r = -iz * sigma
    dA_r, dB_r = dAB(db_r, beta * db_r / d)
    dlog = np.column_stack([
        theta / s2 * (A + kappa * dA_k) + v0 / s2 * dB_k,
        kappa / s2 * A,
        kappa * theta / s2 * (dA_s - 2.0 * A / sigma) + v0 / s2 * (dB_s - 2.0 * B / sigma),
        kappa * theta / s2 * dA_r + v0 / s2 * dB_r,
        B / s2,
    ])
    k = np.log(F / K)
    dprice = -(np.sqrt(F * K)[:, None] / math.pi) * np.real(
        np.exp(1j * np.outer(k, u)) @ ((phi * w / (u * u + 0.25))[:, None] * dlog))
    tv = iv * math.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        vega = F * math.sqrt(T) * np.exp(-0.5 * (k / tv + 0.5 * tv) ** 2) / math.sqrt(2 * math.pi)
        J = np.where(vega[:, None] > 0, dprice / vega[:, None], np.nan)
    return iv, J


# ---------------------------------------------------------------- SABR
SABR_BOX = {"alpha": (1e-4, 5.0), "rho": (-0.999, 0.999), "nu": (1e-4, 10.0)}


def sabr_iv(F, K, T, alpha, beta, rho, nu):
    """Hagan et al. (2002) lognormal implied vol, vectorised in K."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    FK = F * K
    lfk = np.log(F / K)
    omb = 1.0 - beta
    fkb = FK ** (omb / 2.0)
    z = (nu / alpha) * fkb * lfk
    xz = np.log((np.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho))
    zx = np.where(np.abs(z) < 1e-7, 1.0 - 0.5 * rho * z, z / np.where(np.abs(xz) < 1e-300, 1e-300, xz))
    den = fkb * (1.0 + omb ** 2 / 24.0 * lfk ** 2 + omb ** 4 / 1920.0 * lfk ** 4)
    corr = 1.0 + (omb ** 2 / 24.0 * alpha ** 2 / FK ** omb + 0.25 * rho * beta * nu * alpha / fkb
                  + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2) * T
    return alpha / den * zx * corr


def black_price(F, K, T, iv, df=1.0, kind="call"):
    v = np.maximum(iv, 1e-12) * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    c = F * ndtr(d1) - K * ndtr(d1 - v)
    return df * (c if kind == "call" else c - F + K)


# ---------------------------------------------------------------- calibration
def _fit(resid, x0s, lo, hi, good_enough=None, jac="2-point"):
    """Least squares from several starts; stops early once a start reaches cost <= good_enough."""
    best = None
    for x0 in x0s:
        r = least_squares(resid, np.clip(x0, lo + 1e-9, hi - 1e-9), jac=jac, bounds=(lo, hi), x_scale="jac",
                          max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
        if good_enough is not None and best.cost <= good_enough:
            break
    J = best.jac
    dof = max(1, len(best.fun) - len(best.x))
    chi2r = 2.0 * best.cost / dof
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, chi2r)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(len(best.x), np.nan)
    return best, se, chi2r


def _summary(names, x, se, data, model_iv, chi2r, t0, lo, hi, extra=None):
    res = 100.0 * (model_iv - data.iv)
    edge = [n for n, v, a, b in zip(names, x, lo, hi) if v - a < 1e-3 * (b - a) or b - v < 1e-3 * (b - a)]
    out = {"params": {n: float(v) for n, v in zip(names, x)}, "stderr": {n: float(s) for n, s in zip(names, se)},
           "rmse_vol_pts": float(np.sqrt(np.mean(res ** 2))), "max_abs_residual_vol_pts": float(np.max(np.abs(res))),
           "reduced_chi2": float(chi2r), "n_quotes_used": int(len(res)), "on_edge": edge,
           "quotes": [{"T": float(t), "K": float(k), "iv": float(a), "model_iv": float(m)}
                      for t, k, a, m in zip(data.T, data.K, data.iv, model_iv)],
           "fit_ms": round(1000 * (time.perf_counter() - t0), 1)}
    if edge:
        out["warnings"] = [f"parameters at the edge of the allowed range: {', '.join(edge)}"]
    if extra:
        out.update(extra)
    return out


def _clean(quotes, S0, r, q, forwards, default_spread):
    d = prepare(quotes, S0, r, q, forwards, default_spread)
    ok = np.isfinite(d.iv) & (d.iv > 0) & (d.T > 0) & (d.K > 0)
    if ok.sum() < 4:
        raise ValueError("need at least 4 usable quotes (iv or price inside no-arbitrage bounds)")
    for f in ("T", "K", "F", "iv", "spread"):
        setattr(d, f, getattr(d, f)[ok])
    return d


def calibrate_heston(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, default_spread=0.005):
    """Fit (kappa, theta, sigma, rho, v0) to implied vols across maturities."""
    t0 = time.perf_counter()
    d = _clean(quotes, S0, r, q, forwards, default_spread)
    groups = [(t, np.where(d.T == t)[0]) for t in np.unique(d.T)]

    def model(x, fast=False):
        out = np.empty(len(d.iv))
        for t, idx in groups:
            out[idx] = heston_iv(d.F[idx][0], d.K[idx], t, *x, fast=fast)
        return out

    def resid(x):
        m = model(x, fast=True)
        return np.where(np.isfinite(m), (m - d.iv) / d.spread, 50.0)

    def jac_of(fast):
        def jac(x):                     # analytic: one pass instead of 5 finite-difference repricings
            J = np.zeros((len(d.iv), 5))
            for t, idx in groups:
                _, Jt = heston_iv_jac(d.F[idx][0], d.K[idx], t, *x, fast=fast)
                J[idx] = np.nan_to_num(Jt)
            return J / d.spread[:, None]
        return jac

    names = list(HESTON_BOX)
    lo, hi = np.array([b[0] for b in HESTON_BOX.values()]), np.array([b[1] for b in HESTON_BOX.values()])
    atm = float(np.median(d.iv)) ** 2
    starts = [np.array([k, atm, s, rh, atm]) for k, s, rh in ((1.5, 0.5, -0.6), (4.0, 1.0, -0.3), (0.5, 0.3, 0.0))]
    best, se, chi2r = _fit(resid, starts, lo, hi, good_enough=0.5 * len(d.iv), jac=jac_of(True))   # chi2 per quote <= 1

    def resid_full(x):
        m = model(x)
        return np.where(np.isfinite(m), (m - d.iv) / d.spread, 50.0)
    best, se, chi2r = _fit(resid_full, [best.x], lo, hi, jac=jac_of(False))   # short polish with the full 256-node quadrature
    x = best.x
    feller = 2 * x[0] * x[1] - x[2] ** 2
    extra = {"feller_satisfied": bool(feller >= 0)} if len(groups) > 1 else {
        "feller_satisfied": bool(feller >= 0), "warnings": ["one maturity only: kappa, theta and v0 are poorly identified"]}
    return _summary(names, x, se, d, model(x), chi2r, t0, lo, hi, extra)


def calibrate_sabr(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, beta=1.0, default_spread=0.005):
    """Fit (alpha, rho, nu) per maturity with fixed beta (SABR is a single-maturity model)."""
    t0 = time.perf_counter()
    d = _clean(quotes, S0, r, q, forwards, default_spread)
    names = list(SABR_BOX)
    lo, hi = np.array([b[0] for b in SABR_BOX.values()]), np.array([b[1] for b in SABR_BOX.values()])
    fits, model_all = {}, np.empty(len(d.iv))
    for t in np.unique(d.T):
        idx = np.where(d.T == t)[0]
        if len(idx) < 3:
            continue
        F, K, iv, sp = d.F[idx][0], d.K[idx], d.iv[idx], d.spread[idx]
        atm = float(iv[np.argmin(np.abs(np.log(K / F)))])
        a0 = atm * F ** (1.0 - beta)

        def resid(x, F=F, K=K, iv=iv, sp=sp, t=t):
            m = sabr_iv(F, K, t, x[0], beta, x[1], x[2])
            return np.where(np.isfinite(m), (m - iv) / sp, 50.0)
        best, se, chi2r = _fit(resid, [np.array([a0, -0.3, 0.5]), np.array([a0, 0.0, 1.5])], lo, hi)
        model_all[idx] = sabr_iv(F, K, t, best.x[0], beta, best.x[1], best.x[2])
        fits[f"{t:g}"] = {"params": {n: float(v) for n, v in zip(names, best.x)},
                          "stderr": {n: float(s) for n, s in zip(names, se)}, "reduced_chi2": float(chi2r)}
    if not fits:
        raise ValueError("SABR needs at least 3 quotes per maturity")
    keep = np.concatenate([np.where(d.T == float(t))[0] for t in fits])
    res = 100.0 * (model_all[keep] - d.iv[keep])
    return {"beta": beta, "maturities": fits, "rmse_vol_pts": float(np.sqrt(np.mean(res ** 2))),
            "max_abs_residual_vol_pts": float(np.max(np.abs(res))), "n_quotes_used": int(len(keep)),
            "quotes": [{"T": float(d.T[i]), "K": float(d.K[i]), "iv": float(d.iv[i]), "model_iv": float(model_all[i])}
                       for i in keep], "fit_ms": round(1000 * (time.perf_counter() - t0), 1)}

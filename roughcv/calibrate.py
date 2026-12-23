"""Calibrate rough Bergomi (H, eta, rho, xi) to market option quotes with the
instant-pricing surrogate.

Each model evaluation is about a millisecond, so a full multi-start
least-squares fit plus a profile likelihood in H takes well under a second.

Design (Claude's plan, refined by a Gemini Pro design review):
  * residuals in implied vol, weighted by 1 / sqrt(spread^2 + surrogate^2),
    where spread is the quote's bid-ask half-width in vol (default 0.5 vol pt)
    and surrogate is the model's own 68% conformal half-width, so surrogate
    error and market noise both enter the fit and the error bars;
  * optimiser coordinates (H, log(eta * Tbar^H), atanh(rho), log xi) with Tbar the
    geometric-mean maturity: at a single maturity only eta T^H is identified, so
    this decouples H from eta and flattens the H-eta valley;
  * multi-start trust-region least squares (scipy), analytic Jacobian by
    backpropagation through the networks;
  * honest uncertainty: H from a profile likelihood (re-fit the other
    parameters on a grid of H), the others from the weighted Jacobian
    covariance scaled by max(1, reduced chi-square);
  * flags for parameters on the training-box edge, quotes the surrogate cannot
    price (maturity or moneyness outside its range), and butterfly arbitrage on
    the fitted smiles.

xi is flat (one forward-variance level) by default.  xi_mode="per_maturity"
fits one level per maturity (the average forward variance to that date):
a first-order approximation that is fine for a mild term structure but biases
H and eta under steep backwardation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.stats import chi2

from .surrogate import Surrogate, default


def black_iv(price, F, K, T, df=1.0, kind="call"):
    """Black implied vol by bisection (vectorised).  NaN when price is outside no-arbitrage bounds."""
    price, F, K, T = (np.asarray(a, dtype=float) for a in np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (price, F, K, T))))
    df = np.broadcast_to(np.asarray(df, dtype=float), price.shape)
    kind = np.broadcast_to(np.asarray(kind), price.shape)
    c = price / df + np.where(kind == "put", F - K, 0.0)        # undiscounted call by parity
    intrinsic = np.maximum(F - K, 0.0)
    bad = (c <= intrinsic + 1e-14) | (c >= F)
    lo, hi = np.full(c.shape, 1e-6), np.full(c.shape, 5.0)
    sq = np.sqrt(T)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        v = mid * sq
        d1 = (np.log(F / K) + 0.5 * v * v) / v
        up = F * ndtr(d1) - K * ndtr(d1 - v) < c
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    out = np.where(bad, np.nan, 0.5 * (lo + hi))
    return out if out.ndim else float(out)


@dataclass
class Quotes:
    T: np.ndarray
    K: np.ndarray
    F: np.ndarray
    iv: np.ndarray
    spread: np.ndarray


def prepare(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, default_spread=0.005):
    """quotes: list of dicts with T, K and either iv or price (+ kind 'call'/'put'),
    optional spread (bid-ask half-width in vol units, e.g. 0.004 = 0.4 vol pt)."""
    T = np.array([float(x["T"]) for x in quotes])
    K = np.array([float(x["K"]) for x in quotes])
    if forwards:
        fw = {round(float(k), 8): float(v) for k, v in forwards.items()}
        F = np.array([fw.get(round(t, 8), S0 * math.exp((r - q) * t)) for t in T])
    else:
        F = S0 * np.exp((r - q) * T)
    iv = np.full(len(T), np.nan)
    for i, x in enumerate(quotes):
        if x.get("iv") is not None:
            iv[i] = float(x["iv"])
        elif x.get("price") is not None:
            iv[i] = black_iv(float(x["price"]), F[i], K[i], T[i], math.exp(-r * T[i]), x.get("kind", "call"))
    spread = np.array([float(x.get("spread") or default_spread) for x in quotes])
    return Quotes(T, K, F, iv, np.maximum(spread, 1e-4))


class Calibrator:
    def __init__(self, data: Quotes, xi_mode="flat", sg: Surrogate | None = None):
        self.sg = sg or default()
        self.xi_mode = xi_mode
        box = self.sg.box
        tlo, thi = self.sg.t_range
        self.reason = np.full(len(data.T), "", dtype=object)
        self.reason[~np.isfinite(data.iv)] = "price outside no-arbitrage bounds"
        self.reason[(data.T < tlo) | (data.T > thi)] = "maturity outside the model's range"
        # moneyness: use the ATM-ish level of each maturity as a xi proxy; keep a 10% margin
        k = np.log(data.K / data.F)
        self.mats = np.unique(data.T[self.reason == ""])
        xi0 = {}
        for t in self.mats:
            m = (data.T == t) & (self.reason == "")
            j = np.argmin(np.abs(k[m]))
            xi0[t] = float(np.clip(data.iv[m][j] ** 2, box[3][0], box[3][1]))
        zlo, zhi = 0.9 * self.sg.z_range[0], 0.9 * self.sg.z_range[1]
        for i in np.where(self.reason == "")[0]:
            z = k[i] / math.sqrt(xi0[data.T[i]] * data.T[i])
            if not zlo <= z <= zhi:
                self.reason[i] = "strike too far from the money for the surrogate"
        self.used = self.reason == ""
        d = self.d = Quotes(*(getattr(data, f)[self.used] for f in ("T", "K", "F", "iv", "spread")))
        self.all = data
        if len(d.T) < 4:
            raise ValueError(f"need at least 4 usable quotes, got {len(d.T)}")
        self.k = np.log(d.K / d.F)
        self.mats = np.unique(d.T)                       # maturities that still have usable quotes
        self.mat_idx = np.searchsorted(self.mats, d.T)
        self.w = None
        self.xi0 = np.array([xi0[t] for t in self.mats])
        self.Tbar = float(np.exp(np.mean(np.log(self.mats))))
        self.n_xi = len(self.mats) if xi_mode == "per_maturity" else 1
        self.box = box

    # --- coordinates: x = (H, u = log(eta Tbar^H), a = atanh(rho), log xi ...) ---
    def to_params(self, x):
        H = x[0]
        eta = math.exp(x[1] - H * math.log(self.Tbar))
        rho = math.tanh(x[2])
        xis = np.exp(x[3:])
        return H, eta, rho, xis

    def from_params(self, H, eta, rho, xis):
        return np.concatenate([[H, math.log(eta) + H * math.log(self.Tbar), math.atanh(rho)], np.log(xis)])

    def bounds(self):
        b = self.box
        lt = math.log(self.Tbar)
        ulo = math.log(b[1][0]) + min(b[0][0] * lt, b[0][1] * lt)
        uhi = math.log(b[1][1]) + max(b[0][0] * lt, b[0][1] * lt)
        lo = [b[0][0], ulo, math.atanh(b[2][0])] + [math.log(b[3][0])] * self.n_xi
        hi = [b[0][1], uhi, math.atanh(b[2][1])] + [math.log(b[3][1])] * self.n_xi
        return np.array(lo), np.array(hi)

    def _rows(self, x):
        H, eta, rho, xis = self.to_params(x)
        eta_c = min(max(eta, self.box[1][0]), self.box[1][1])  # u-bounds are wider than the eta box
        xi_q = xis[self.mat_idx] if self.n_xi > 1 else np.full(len(self.k), xis[0])
        z = self.k / np.sqrt(xi_q * self.d.T)
        zc = np.clip(z, *self.sg.z_range)
        X = np.column_stack([np.full(len(z), H), np.full(len(z), eta_c), np.full(len(z), rho), xi_q, self.d.T, zc])
        return X, z, zc, eta_c != eta, (H, eta, rho, xis, xi_q)

    def _weights(self, X, s):
        """Residual weights, held fixed while the parameters move.

        The surrogate's error band depends on the parameters, and jumps between its calibration bins (H = 0.12).
        Weights that moved with the parameters rewarded fits for landing where the band is wide, which pulled H
        towards 0.12 (versions up to 1.8). So: quote spreads only at first, then the band at the current fit."""
        return self.w if self.w is not None else 1.0 / self.d.spread

    def _update_weights(self, x):
        self.w = None
        X, *_ = self._rows(x)
        _, s = self.sg.predict_rows(X)
        self.w = 1.0 / np.sqrt(self.d.spread ** 2 + self.sg.half_width(X, s, 68) ** 2)

    def residuals(self, x):
        X, *_ = self._rows(x)
        m, s, _ = self.sg.predict_grad(X)
        return (m - self.d.iv) * self._weights(X, s)

    def jac(self, x):
        X, z, zc, clipped_eta, (H, eta, rho, xis, xi_q) = self._rows(x)
        m, s, g = self.sg.predict_grad(X)
        w = self._weights(X, s)
        inside = (z == zc).astype(float)
        lt = math.log(self.Tbar)
        J = np.zeros((len(z), len(x)))
        # chain rule from (H, eta, rho, xi) at fixed K to optimiser coordinates
        d_eta = 0.0 if clipped_eta else 1.0
        J[:, 0] = g[:, 0] + g[:, 1] * d_eta * eta * (-lt)
        J[:, 1] = g[:, 1] * d_eta * eta
        J[:, 2] = g[:, 2] * (1 - rho ** 2)
        dxi = (g[:, 3] + g[:, 5] * inside * (-z / (2 * xi_q))) * xi_q   # d/d log xi
        if self.n_xi == 1:
            J[:, 3] = dxi
        else:
            J[np.arange(len(z)), 3 + self.mat_idx] = dxi
        return J * w[:, None]

    def fit(self, starts=8, fixed_H=None, refine=True):
        self.w = None
        lo, hi = self.bounds()
        if fixed_H is not None:
            lo, hi = lo.copy(), hi.copy()
            lo[0], hi[0] = fixed_H - 1e-9, fixed_H + 1e-9
        from scipy.stats import qmc
        u = qmc.Sobol(3, scramble=True, seed=11).random(starts)
        b = self.box
        best = None
        xi_start = self.xi0 if self.n_xi > 1 else np.array([np.median(self.xi0)])
        for p in u:
            H = fixed_H if fixed_H is not None else b[0][0] + p[0] * (b[0][1] - b[0][0])
            eta = math.exp(math.log(b[1][0]) + p[1] * math.log(b[1][1] / b[1][0]))
            rho = b[2][0] + p[2] * (b[2][1] - b[2][0])
            x0 = np.clip(self.from_params(H, eta, rho, xi_start), lo + 1e-9, hi - 1e-9)
            res = least_squares(self.residuals, x0, jac=self.jac, bounds=(lo, hi), method="trf",
                                x_scale="jac", xtol=1e-10, ftol=1e-10, max_nfev=200)
            if best is None or res.cost < best.cost:
                best = res
        for _ in range(2 if refine else 0):              # iteratively reweighted: band at the fit, then refit
            self._update_weights(best.x)
            best = least_squares(self.residuals, np.clip(best.x, lo + 1e-12, hi - 1e-12), jac=self.jac, bounds=(lo, hi),
                                 method="trf", x_scale="jac", xtol=1e-10, ftol=1e-10, max_nfev=200)
        return best

    def profile_H(self, x_best, cost_best, scale, n=13):
        """Profile likelihood in H: chi2(H) re-fitting the other parameters."""
        b = self.box
        grid = np.linspace(b[0][0], b[0][1], n)
        lo, hi = self.bounds()
        out = []
        for H in grid:
            lo2, hi2 = lo.copy(), hi.copy()
            lo2[0], hi2[0] = H - 1e-9, H + 1e-9
            x0 = x_best.copy()
            x0[1] = x_best[1]
            x0[0] = H
            x0 = np.clip(x0, lo2 + 1e-12, hi2 - 1e-12)
            r = least_squares(self.residuals, x0, jac=self.jac, bounds=(lo2, hi2), method="trf",
                              x_scale="jac", max_nfev=100)
            out.append(2 * (r.cost - cost_best) / scale)
        return grid, np.array(out)

    def interval_H(self, x_best, cost_best, scale, level=0.95, iters=9):
        """Profile-likelihood interval for H: the H on each side where chi2(H) crosses its quantile.

        The edges are found by stepping out from the optimum and bisecting (re-fitting the other
        parameters each time), so the interval is resolved however sharply the quotes pin H down."""
        crit, (blo, bhi) = chi2.ppf(level, 1), self.box[0]
        lo, hi = self.bounds()

        def excess(H, x0):
            lo2, hi2 = lo.copy(), hi.copy()
            lo2[0], hi2[0] = H - 1e-9, H + 1e-9
            x = x0.copy()
            x[0] = H
            r = least_squares(self.residuals, np.clip(x, lo2 + 1e-12, hi2 - 1e-12), jac=self.jac, bounds=(lo2, hi2),
                              method="trf", x_scale="jac", max_nfev=60)
            return 2 * (r.cost - cost_best) / scale - crit, r.x
        out = []
        for side, edge in ((-1, blo), (1, bhi)):
            a, xa, step, b = x_best[0], x_best, 0.004, None
            while b is None:
                H = min(max(a + side * step, blo), bhi)
                f, x = excess(H, xa)
                if f > 0:
                    b = H
                elif H == edge:                          # not rejected up to the edge of the model's range
                    break
                else:
                    a, xa, step = H, x, 2 * step
            if b is None:
                out.append(float(edge))
                continue
            for _ in range(iters):
                mid = 0.5 * (a + b)
                f, x = excess(mid, xa)
                if f > 0:
                    b = mid
                else:
                    a, xa = mid, x
            out.append(float(b))
        return out


def butterfly_violations(sg, H, eta, rho, xi, T, F, n=121):
    """Count strikes where the fitted call price is not convex in strike (static arbitrage)."""
    zlo, zhi = sg.z_range
    k = np.linspace(zlo, zhi, n) * math.sqrt(xi * T)
    K = F * np.exp(k)
    X = np.column_stack([np.tile([H, eta, rho, xi, T], (n, 1)), np.linspace(zlo, zhi, n)])
    iv = sg.predict_rows(X)[0]
    v = iv * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    C = F * ndtr(d1) - K * ndtr(d1 - v)
    dK = np.diff(K)
    slope = np.diff(C) / dK
    conv = np.diff(slope)
    return int(np.sum(conv < -1e-10 * F))


def auto_time_scale(data: Quotes, sg: Surrogate) -> float:
    """Clock change for high-vol markets (crypto).  Rough Bergomi is invariant under
    T -> cT, xi -> xi/c, eta -> eta c^-H (implied vol -> iv/sqrt(c), total variance unchanged),
    so a market whose vols exceed the model's xi range is fitted on a slower clock and
    mapped back exactly.  Returns c >= 1, capped so the longest maturity stays in range."""
    ok = np.isfinite(data.iv) & (data.T > 0)
    if not ok.any():
        return 1.0
    k = np.abs(np.log(data.K / data.F))
    atm = [data.iv[ok & (data.T == t)][np.argmin(k[ok & (data.T == t)])] ** 2 for t in np.unique(data.T[ok])]
    c = max(1.0, float(np.median(atm)) / (0.6 * sg.box[3][1]))   # ATM variance at 60% of the xi ceiling
    return float(max(1.0, min(c, sg.t_range[1] / float(np.max(data.T[ok])))))


def calibrate(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, xi_mode="flat", starts=4,
              default_spread=0.005, profile=True, sg: Surrogate | None = None, time_scale="auto"):
    """Fit rough Bergomi to quotes.  Returns a JSON-ready dict (in the market's own clock)."""
    import time
    t0 = time.perf_counter()
    sg = sg or default()
    data = prepare(quotes, S0, r, q, forwards, default_spread)
    c = auto_time_scale(data, sg) if time_scale == "auto" else float(time_scale or 1.0)
    if c != 1.0:
        sc = math.sqrt(c)
        data = Quotes(data.T * c, data.K, data.F, data.iv / sc, data.spread / sc)
    cal = Calibrator(data, xi_mode, sg)
    res = cal.fit(starts)
    H, eta, rho, xis = cal.to_params(res.x)
    n, p = len(res.fun), len(res.x)
    dof = max(n - p, 1)
    red_chi2 = 2 * res.cost / dof
    scale = max(1.0, red_chi2)
    # Jacobian covariance in natural parameters
    J = res.jac
    try:
        cov_x = np.linalg.pinv(J.T @ J) * scale
    except np.linalg.LinAlgError:
        cov_x = np.full((p, p), np.nan)
    lt = math.log(cal.Tbar)
    # d natural / d x
    D = np.zeros((3 + len(xis), p))
    D[0, 0] = 1.0
    D[1, 0], D[1, 1] = -eta * lt, eta
    D[2, 2] = 1 - rho ** 2
    for i in range(len(xis)):
        D[3 + i, 3 + i] = xis[i]
    cov = D @ cov_x @ D.T
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    corr_H_eta = float(cov[0, 1] / (se[0] * se[1])) if se[0] > 0 and se[1] > 0 else None
    # map back from the fitting clock (see auto_time_scale): eta c^H, xi c, T / c, vols x sqrt(c)
    ch, sc = c ** H, math.sqrt(c)
    out_params = {"H": H, "eta": eta * ch, "rho": rho}
    stderr = {"H": se[0], "eta": se[1] * ch, "rho": se[2]}
    if cal.n_xi == 1:
        out_params["xi"] = float(xis[0] * c)
        stderr["xi"] = se[3] * c
    else:
        out_params["xi"] = {f"{t / c:g}": float(v * c) for t, v in zip(cal.mats, xis)}
        stderr["xi"] = {f"{t / c:g}": float(v * c) for t, v in zip(cal.mats, se[3:])}
    H_interval = None
    if profile:
        H_interval = cal.interval_H(res.x, res.cost, scale)
        grid, prof = cal.profile_H(res.x, res.cost, scale)          # a second plausible region, if any, widens it
        ok = grid[prof <= chi2.ppf(0.95, 1)]
        if len(ok):
            H_interval = [min(H_interval[0], float(ok.min())), max(H_interval[1], float(ok.max()))]
        # The profile treats the surrogate's errors as independent across quotes, but they move together.
        # Add the spread of H over the ensemble members (first order: dH = G dev) in quadrature.
        Xm, *_ = cal._rows(res.x)
        P = cal.sg.predict_members(Xm)
        Jm = cal.jac(res.x)
        G = (np.linalg.pinv(Jm.T @ Jm) @ Jm.T)[0] * cal._weights(Xm, P.std(0))
        s_model = float(np.std((P - P.mean(0)) @ G))
        H_interval = [float(np.clip(H + sg_ * math.hypot(abs(e - H), 1.96 * s_model), cal.box[0][0], cal.box[0][1]))
                      for sg_, e in zip((-1, 1), H_interval)]
    b = cal.box
    on_edge = [nm for nm, v, (lo, hi) in zip(("H", "eta", "rho"), (H, eta, rho), b[:3])
               if min(v - lo, hi - v) < 1e-3 * (hi - lo)]
    if np.any((xis - b[3][0] < 1e-3 * (b[3][1] - b[3][0])) | (b[3][1] - xis < 1e-3 * (b[3][1] - b[3][0]))):
        on_edge.append("xi")
    # Quote sensitivities (implicit function theorem at the optimum, Gauss-Newton form):
    # J^T r = 0  =>  d x / d iv_i = (J^T J)^+ J^T diag(w), with w the residual weights (r = (m - iv) w).
    Jw = cal.jac(res.x)
    Xq, *_ = cal._rows(res.x)
    _, s_q, _ = cal.sg.predict_grad(Xq)
    w_q = cal._weights(Xq, s_q)
    dx_div = np.linalg.pinv(Jw.T @ Jw) @ Jw.T * w_q[None, :]          # (p, n_used), per unit of fitting-clock vol
    dnat = D @ dx_div / math.sqrt(c) * 0.01                           # per 1 vol pt of the market quote
    sens = {"H": dnat[0], "eta": ch * (dnat[1] + eta * math.log(c) * dnat[0]) if c != 1.0 else dnat[1],
            "rho": dnat[2]}
    if cal.n_xi == 1:
        sens["xi"] = dnat[3] * c
    # model vols on all usable quotes
    X, z, zc, _, _ = cal._rows(res.x)
    m, s, _ = cal.sg.predict_grad(X)
    band = cal.sg.half_width(X, s, 95)
    resid = (m - cal.d.iv)
    quotes_out = []
    j = 0
    for i in range(len(data.T)):
        row = {"T": float(data.T[i] / c), "K": float(data.K[i]),
               "market_iv": None if not np.isfinite(data.iv[i]) else float(data.iv[i] * sc)}
        if cal.used[i]:
            row.update(model_iv=float(m[j] * sc), residual_vol_pts=float(100 * resid[j] * sc),
                       model_band95_vol_pts=float(100 * band[j] * sc), clipped=bool(z[j] != zc[j]),
                       sensitivity_per_vol_pt={k_: float(v_[j]) for k_, v_ in sens.items()})
            j += 1
        else:
            row["excluded"] = cal.reason[i]
        quotes_out.append(row)
    arb = {}
    for t in cal.mats:
        F = float(cal.d.F[cal.d.T == t][0])
        xi_t = float(xis[np.searchsorted(cal.mats, t)] if cal.n_xi > 1 else xis[0])
        arb[f"{t / c:g}"] = butterfly_violations(cal.sg, H, min(max(eta, b[1][0]), b[1][1]), rho, xi_t, t, F)
    warnings = []
    if len(cal.mats) < 2:
        warnings.append("one maturity only: H and eta are not separately identified (only eta*T^H is)")
    elif cal.mats[-1] / cal.mats[0] < 2:
        warnings.append("maturities span less than a factor of 2: H is weakly identified (see H_interval95)")
    if on_edge:
        warnings.append("parameter(s) on the edge of the model's range: " + ", ".join(on_edge))
    if any(arb.values()):
        warnings.append("fitted smile has butterfly arbitrage at some strikes (see butterfly_violations)")
    if (~cal.used).any():
        warnings.append(f"{int((~cal.used).sum())} quote(s) excluded (see quotes[].excluded)")
    return {
        "model": "rough Bergomi (flat xi)" if cal.n_xi == 1 else "rough Bergomi (per-maturity xi, approximation)",
        "params": {k: (float(v) if not isinstance(v, dict) else v) for k, v in out_params.items()},
        "stderr": {k: (float(v) if not isinstance(v, dict) else v) for k, v in stderr.items()},
        "H_interval95": H_interval,
        "corr_H_eta": corr_H_eta,
        "rmse_vol_pts": float(100 * sc * np.sqrt(np.mean(resid ** 2))),
        "max_abs_residual_vol_pts": float(100 * sc * np.max(np.abs(resid))),
        "reduced_chi2": float(red_chi2),
        "n_quotes_used": int(cal.used.sum()),
        "maturities": [float(t / c) for t in cal.mats],
        "time_scale": c,
        "on_edge": on_edge,
        "butterfly_violations": arb,
        "H_driven_by": [{"T": quotes_out[i]["T"], "K": quotes_out[i]["K"],
                         "dH_per_vol_pt": quotes_out[i]["sensitivity_per_vol_pt"]["H"]}
                        for i in sorted((i for i, row in enumerate(quotes_out) if "sensitivity_per_vol_pt" in row),
                                        key=lambda i: -abs(quotes_out[i]["sensitivity_per_vol_pt"]["H"]))[:5]],
        "warnings": warnings,
        "quotes": quotes_out,
        "fit_ms": 1000 * (time.perf_counter() - t0),
        "optimizer": {"nfev": int(res.nfev), "status": int(res.status), "starts": starts},
    }

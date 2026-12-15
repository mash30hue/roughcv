"""Rough Bergomi calibration with an exact, model-free forward-variance curve.

Maths.  In rough Bergomi E[V_t] = xi0(t), so each maturity's variance-swap level
w(T) = int_0^T xi0 = 2 int OTM(k) e^{-k} dk is read off its smile with no model (fwdvar.py).
That pins the whole curve xi0(t) (piecewise constant between maturities), so only H, eta, rho are fitted.

Pass 1 fits H, eta, rho and one flat-equivalent level xi_bar(T) = w(T)/T per maturity with the
surrogate (the model-free curve is reported alongside as an independent check; it is only as good as
the strike range, so it is not imposed).  Pass 2 (exact=True) removes the remaining shape error: at the pass-1 optimum,
Monte Carlo prices each maturity twice on the same random numbers, once with the true curve and once
with xi_bar(T); the difference (common random numbers, so little noise) is added to the surrogate and
H, eta, rho are refitted.  The result is exact up to Monte Carlo error, which is reported.
"""
from __future__ import annotations

import math
import time

import numpy as np
from .audit import mc_smile
from .calibrate import Calibrator, Quotes, auto_time_scale, prepare
from .fwdvar import forward_variance_curve, xi_on_grid
from .surrogate import Surrogate, default


def _curve_from_levels(T, xbar):
    """Forward-variance pieces from flat-equivalent levels xi_bar(T_i) = w(T_i)/T_i (w kept nondecreasing)."""
    T = np.asarray(T, float)
    w = np.maximum.accumulate(np.asarray(xbar) * T)
    return {"T": T, "xi": np.diff(np.r_[0.0, w]) / np.diff(np.r_[0.0, T]), "w": w}


class _Shifted(Calibrator):
    """Calibrator whose model ivs carry a fixed Monte Carlo curve-shape correction."""
    offset = 0.0

    def residuals(self, x):
        X, *_ = self._rows(x)
        m, s, _ = self.sg.predict_grad(X)
        return (m + self.offset - self.d.iv) * self._weights(X, s)


def calibrate_curve(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, default_spread=0.005, exact=True,
                    n_paths=20_000, starts=4, sg: Surrogate | None = None, seed=0, passes=2):
    t0 = time.perf_counter()
    sg = sg or default()
    data = prepare(quotes, S0, r, q, forwards, default_spread)
    c = auto_time_scale(data, sg)
    sc = math.sqrt(c)
    d = Quotes(data.T * c, data.K, data.F, data.iv / sc, data.spread / sc)      # exact clock change
    cal = _Shifted(d, "per_maturity", sg)
    warnings = []
    # model-free curve from every maturity with >= 3 usable quotes
    smiles = []
    for t in cal.mats:
        m = cal.d.T == t
        if m.sum() >= 3:
            o = np.argsort(cal.k[m])
            smiles.append({"T": t, "k": cal.k[m][o], "iv": cal.d.iv[m][o]})
    free = forward_variance_curve(smiles) if smiles else None
    if free:
        warnings += free["warnings"]
    best = cal.fit(starts)
    mc_se, corr = None, np.zeros(len(cal.d.T))
    for _ in range(passes if exact else 0):
        H, eta, rho, xis = cal.to_params(best.x)
        fitted = _curve_from_levels(cal.mats, xis)
        fn = lambda s: float(xi_on_grid(fitted, s))
        ses = []
        for i, t in enumerate(cal.mats):
            g = np.where(cal.mat_idx == i)[0]
            mny = cal.d.K[g] / cal.d.F[g]
            iv_c, se = mc_smile(H, eta, rho, fn, t, mny, n_paths=n_paths, seed=seed)
            iv_f, _ = mc_smile(H, eta, rho, float(xis[i]), t, mny, n_paths=n_paths, seed=seed)
            corr[g] = iv_c - iv_f                   # same random numbers: the difference has little noise
            ses.append(se)
        mc_se = float(np.median(np.concatenate(ses)))
        cal.offset = corr
        best = _refit(cal, best.x)
    H, eta_f, rho, xis = cal.to_params(best.x)
    fitted = _curve_from_levels(cal.mats, xis)
    X, *_ = cal._rows(best.x)
    fit = cal.sg.predict_grad(X)[0] + corr
    rows = [{"T": float(cal.d.T[j] / c), "K": float(cal.d.K[j]), "iv": float(cal.d.iv[j] * sc),
             "model_iv": float(fit[j] * sc), "curve_correction_vol_pts": float(corr[j] * sc * 100)}
            for j in range(len(fit))]
    out = {
        "params": {"H": float(H), "eta": float(eta_f * c ** H), "rho": float(rho)},
        "forward_variance_curve": {"T": (fitted["T"] / c).tolist(), "xi": (fitted["xi"] * c).tolist()},
        "rmse_vol_pts": float(np.sqrt(np.mean((fit - cal.d.iv) ** 2)) * sc * 100),
        "exact_curve_pass": bool(exact),
        "max_curve_correction_vol_pts": float(np.max(np.abs(corr)) * sc * 100),
        "mc_stderr_vol_pts": None if mc_se is None else mc_se * sc * 100,
        "n_used": int(cal.used.sum()), "n_quotes_used": int(cal.used.sum()), "n_quotes": int(len(d.T)), "time_scale": c,
        "quotes": rows, "warnings": warnings, "fit_seconds": time.perf_counter() - t0,
    }
    if free:
        out["model_free_curve"] = {"T": (free["T"] / c).tolist(), "xi": (free["xi"] * c).tolist()}
    return out


def _refit(cal, x0):
    from scipy.optimize import least_squares
    lo, hi = cal.bounds()
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    return least_squares(cal.residuals, x0, jac=cal.jac, bounds=(lo, hi), method="trf",
                         x_scale="jac", xtol=1e-10, ftol=1e-10, max_nfev=200)

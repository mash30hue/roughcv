"""Bayesian calibration of rough Bergomi with the instant model: a posterior over (H, eta, rho, xi) in seconds.

Likelihood: the calibration residuals r(x) = (model iv - market iv) / sqrt(spread^2 + surrogate band^2), i.e.
quote noise plus the surrogate's own calibrated error, treated as independent Gaussians; tempered by the reduced
chi-square when the model misfits (so a bad fit gives wider, not falsely tight, posteriors). Prior: uniform on the
model's box in (H, log(eta Tbar^H), atanh rho, log xi). Sampler: random-walk Metropolis with the Laplace covariance
of the best fit as proposal (scaled 2.38^2/d), started at the optimum.

Output: posterior quantiles and correlations of the parameters, thinned posterior draws, and posterior-predictive
implied-vol bands on the quoted strikes (model-parameter uncertainty only; the surrogate band is separate).
Validated by a coverage test on synthetic smiles (tests/test_bayes.py, surrogate/check_bayes.py).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .calibrate import Calibrator, Quotes, auto_time_scale, prepare
from .surrogate import Surrogate, default


def posterior(quotes, S0=1.0, r=0.0, q=0.0, forwards=None, n_steps=4000, burn=1000, n_keep=200,
              default_spread=0.005, seed=0, sg: Surrogate | None = None, starts=4):
    t0 = time.perf_counter()
    sg = sg or default()
    data = prepare(quotes, S0, r, q, forwards, default_spread)
    c = auto_time_scale(data, sg)
    sc = math.sqrt(c)
    if c != 1.0:
        data = Quotes(data.T * c, data.K, data.F, data.iv / sc, data.spread / sc)
    cal = Calibrator(data, "flat", sg)
    res = cal.fit(starts)
    n, p = len(res.fun), len(res.x)
    temp = max(1.0, 2 * res.cost / max(n - p, 1))
    J = res.jac
    cov = np.linalg.pinv(J.T @ J) * temp
    lo, hi = cal.bounds()

    def logp(x):
        if np.any(x < lo) or np.any(x > hi):
            return -np.inf
        H, eta, rho, xis = cal.to_params(x)
        if not (cal.box[1][0] <= eta <= cal.box[1][1]):
            return -np.inf
        rr = cal.residuals(x)
        return -0.5 * float(rr @ rr) / temp

    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov * (2.38 ** 2 / p) + 1e-12 * np.eye(p))
    x, lp = res.x.copy(), logp(res.x)
    chain, acc = np.empty((n_steps, p)), 0
    for i in range(n_steps):
        y = x + L @ rng.standard_normal(p)
        ly = logp(y)
        if np.log(rng.random()) < ly - lp:
            x, lp, acc = y, ly, acc + 1
        chain[i] = x
    post = chain[burn:]
    nat = np.array([[*cal.to_params(xx)[:3], cal.to_params(xx)[3][0]] for xx in post])
    # back to the market clock: eta c^H, xi c
    nat[:, 1] *= c ** nat[:, 0]
    nat[:, 3] *= c
    names = ("H", "eta", "rho", "xi")
    qs = np.quantile(nat, [0.05, 0.5, 0.95], axis=0)
    # untempered intervals (quote noise + surrogate error only, no allowance for misfit): under the Gaussian
    # approximation the tempered posterior is the untempered one widened by sqrt(temperature)
    qs_u = qs[1] + (qs[[0, 2]] - qs[1]) / math.sqrt(temp)
    keep = nat[np.linspace(0, len(nat) - 1, n_keep).astype(int)]
    # posterior-predictive smile bands on the used quotes (market clock)
    d = cal.d
    T_mkt = d.T / c
    pred = []
    for th in keep[:: max(1, n_keep // 100)]:
        row = np.empty(len(d.T))
        for t in np.unique(T_mkt):
            m = T_mkt == t
            th_c = (th[0], th[1] * c ** -th[0], th[2], th[3] / c)      # evaluate on the fitting clock
            row[m] = _iv(sg, th_c, float(t) * c, d.K[m] / d.F[m]) * sc
        pred.append(row)
    pred = np.array(pred)
    band = np.nanquantile(pred, [0.05, 0.5, 0.95], axis=0)
    ess = _ess(nat[:, 0])
    return {
        "params_median": {k: float(v) for k, v in zip(names, qs[1])},
        "params_90": {k: [float(a), float(b)] for k, a, b in zip(names, qs[0], qs[2])},
        "params_90_untempered": {k: [float(a), float(b)] for k, a, b in zip(names, qs_u[0], qs_u[1])},
        "corr": np.corrcoef(nat.T).round(3).tolist(), "corr_order": list(names),
        "draws": [{k: float(v) for k, v in zip(names, th)} for th in keep],
        "smile_band90": [{"T": float(t), "K": float(k), "iv": float(iv * sc), "iv_05": float(b0), "iv_50": float(b1),
                          "iv_95": float(b2)} for t, k, iv, b0, b1, b2 in zip(T_mkt, d.K, d.iv, *band)],
        "acceptance": acc / n_steps, "ess_H": float(ess), "temperature": float(temp), "time_scale": c,
        "fit_ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def _iv(sg, th, T, m):
    """Model iv at forward moneyness m = K/F (outside the trained strike range -> NaN)."""
    z = np.log(m) / math.sqrt(th[3] * T)
    ok = (z >= sg.z_range[0]) & (z <= sg.z_range[1])
    out = np.full(len(m), np.nan)
    if ok.any():
        X = np.column_stack([np.tile([th[0], min(max(th[1], sg.box[1][0]), sg.box[1][1]), th[2], th[3], T],
                                     (ok.sum(), 1)), z[ok]])
        out[ok] = sg.predict_rows(X)[0]
    return out


def _ess(x):
    """Effective sample size from the initial positive autocorrelation sum."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    s = 0.0
    for k in range(1, n):
        if ac[k] < 0:
            break
        s += ac[k]
    return n / (1 + 2 * s)

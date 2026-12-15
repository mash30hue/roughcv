"""Training labels for the rough Heston surrogate.

Labels come from the semi-closed-form characteristic function (roughcv.rough_heston_cf:
fractional Adams scheme + Lewis formula). It was checked to be converged in the time grid,
and roughcv's Monte Carlo engine converges to it as its step count grows (the Monte Carlo
has an O(dt^H)-type discretisation bias at 256 steps; the characteristic function does not).

Exact scaling used for the inputs: with c = T, the process V~_s = T V_{Ts} is again rough
Heston on [0, 1] with
    lam~ = lam T^(H+1/2),  theta~ = theta T,  nu~ = nu T^(H+1/2),  V0~ = V0 T,  rho, H unchanged,
and int_0^T V dt = int_0^1 V~ ds, so prices at maturity T equal prices of the scaled model at 1.
So every label is computed at T = 1 in scaled parameters, and the network sees the six scaled
parameters plus the standardised log-strike z = log(K/F) / sqrt(w), where w = int_0^1 E[V~_s] ds is
the expected total variance (a deterministic function of the parameters). Target: log(iv * sqrt(T) / sqrt(w)).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.rough_heston import RoughHeston  # noqa: E402
from roughcv.rough_heston_cf import rough_heston_prices  # noqa: E402

# raw parameter box (annualised); T log-uniform in [1 week, 2 years]
BOX = {"H": (0.05, 0.45), "lam": (0.1, 4.0), "theta": (0.005, 0.16), "nu": (0.05, 1.0),
       "rho": (-0.95, 0.5), "V0": (0.005, 0.16)}
if os.environ.get("RH_VER") == "2":   # v2: rougher and crypto-level variance, as the rough Bergomi v4 model
    BOX.update(H=(0.03, 0.45), theta=(0.005, 0.36), V0=(0.005, 0.36), nu=(0.05, 1.5))
T_LO, T_HI = 1.0 / 52, 2.0
Z = np.linspace(-3.0, 3.0, 15)
MIN_PRICE = 1e-7   # out-of-the-money prices below this are dropped (quadrature error level)


def scaled(H, lam, theta, nu, rho, V0, T):
    return H, lam * T ** (H + 0.5), theta * T, nu * T ** (H + 0.5), rho, V0 * T


def expected_total_var(H, lam, theta, V0, n=256):
    """w = int_0^1 E[V_s] ds in scaled units (trapezoid on the mean-variance solution)."""
    t = np.linspace(0.0, 1.0, n + 1)
    m = RoughHeston(H=H, lam=lam, theta=theta, nu=0.1, rho=0.0, V0=V0, T=1.0).mean_variance(t, n_fine=n)
    return float(np.trapezoid(m, t))


def otm_iv_total(price_otm, k):
    """Black total vol from undiscounted OTM price with F = 1 (puts for k < 0, calls k >= 0)."""
    from scipy.special import ndtr
    K = np.exp(k)
    lo, hi = np.full_like(k, 1e-6), np.full_like(k, 6.0)
    for _ in range(64):
        s = 0.5 * (lo + hi)
        d1 = (-k + 0.5 * s * s) / s
        c = ndtr(d1) - K * ndtr(d1 - s)
        p = np.where(k < 0, c - 1.0 + K, c)
        up = p < price_otm
        lo, hi = np.where(up, s, lo), np.where(up, hi, s)
    return 0.5 * (lo + hi)


def label(raw):
    """raw = (H, lam, theta, nu, rho, V0, T) -> dict with scaled inputs, z grid, target, mask."""
    H, lam, theta, nu, rho, V0, T = raw
    sH, slam, sth, snu, srho, sV0 = scaled(*raw)
    w = expected_total_var(sH, slam, sth, sV0)
    k = Z * np.sqrt(w)
    K = np.exp(k)
    try:
        calls = rough_heston_prices(K, sH, slam, sth, snu, srho, sV0, 1.0, n_steps=200, n_u=200)
    except FloatingPointError:
        return None
    otm = np.where(k < 0, calls - 1.0 + K, calls)
    ok = np.isfinite(otm) & (otm > MIN_PRICE) & (calls < 1.0) & (calls > np.maximum(1.0 - K, 0.0))
    s = otm_iv_total(np.where(ok, otm, 1e-3), k)
    y = np.log(s / np.sqrt(w))          # iv sqrt(T) = total vol s in scaled units
    return {"x": np.array([sH, slam, sth, snu, srho, sV0]), "w": w, "y": np.where(ok, y, np.nan), "raw": np.array(raw)}


def sample_raw(n, seed):
    from scipy.stats import qmc
    u = qmc.Sobol(7, scramble=True, seed=seed).random(n)
    cols = []
    for j, (lo, hi) in enumerate(BOX.values()):
        cols.append(lo + (hi - lo) * u[:, j])
    T = np.exp(np.log(T_LO) + (np.log(T_HI) - np.log(T_LO)) * u[:, 6])
    return np.column_stack(cols + [T])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="surrogate/data_rheston_train.npz")
    a = ap.parse_args()
    raws = sample_raw(a.n, a.seed)
    t0 = time.time()
    res = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap(label, [tuple(r) for r in raws], chunksize=8)):
            res.append(r)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{a.n}  {time.time() - t0:.0f}s", flush=True)
    good = [r for r in res if r is not None]
    np.savez_compressed(a.out, X=np.array([r["x"] for r in good]), W=np.array([r["w"] for r in good]),
                        Y=np.array([r["y"] for r in good]), RAW=np.array([r["raw"] for r in good]), Z=Z,
                        box=np.array(list(BOX.values())), t_range=np.array([T_LO, T_HI]))
    print(f"saved {len(good)}/{a.n} sets, {np.isfinite(np.array([r['y'] for r in good])).mean():.3f} labels finite, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

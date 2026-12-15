"""Training labels for the rough Bergomi surrogate.

For each parameter vector theta = (H, eta, rho, xi) one Monte Carlo run on a
fine grid yields implied vols for all maturities and strikes at once.

Variance reduction (the point of roughcv):
  * conditional (mixing) Monte Carlo: given the vol driver W1, log S_T is
    Gaussian, so the payoff is replaced by a Black-Scholes price with spot
    S1 = exp(rho int sqrt(V) dW1 - rho^2/2 int V dt) and total variance
    (1 - rho^2) int V dt.  The label is smooth in strike.
  * control variate: E[S1] = 1 exactly for the discrete scheme (each step is
    an exact exponential martingale increment), regressed per strike.
  * antithetic W1.
Each label carries its Monte Carlo standard error so that the error bars of
the network can be checked against label noise.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.models import RoughBergomi  # noqa: E402

VER = os.environ.get("ROUGHCV_SURR_VERSION", "2")
V3 = VER in ("3", "4")
V4 = VER == "4"   # v4: also H down to 0.02, eta up to 4, xi up to 0.36 (crypto-level variance)   # v3: rho up to +0.5, maturities from 1 week, wider strikes
KAPPA = 0  # same scheme as the roughcv Monte Carlo engine; kappa=1 kept for experiments
N_STEPS, T_MAX = 320, 2.0
N_TOP = 256  # steps over each parameter vector's own horizon: every label has >= 64 steps                       # dt = 1/160
MATURITIES = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
T_IDX = np.rint(MATURITIES / (T_MAX / N_STEPS)).astype(int)
Z = np.linspace(-3.0, 3.0, 15) if V3 else np.linspace(-2.5, 2.0, 13)   # k = z * sqrt(xi * T)
BOX = {"H": (0.02 if V4 else 0.04, 0.45), "eta": (0.5, 4.0 if V4 else 3.0), "rho": (-0.95, 0.5) if V3 else (-0.95, -0.1),
       "xi": (0.01, 0.36 if V4 else 0.16)}
T_LO = 1.0 / 52 if V3 else 0.1                  # shortest maturity


def bs_call(F, K, s):
    """Undiscounted Black call, total vol s (arrays broadcast)."""
    s = np.maximum(s, 1e-12)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    return F * ndtr(d1) - K * ndtr(d1 - s)


def implied_total_vol(price, k):
    """Black total vol from an out-of-the-money undiscounted price with F = 1, K = e^k.
    Bisection in s: robust and vectorised (60 halvings -> 1e-18 relative)."""
    K = np.exp(k)
    otm_put = k < 0
    lo, hi = np.full_like(price, 1e-6), np.full_like(price, 5.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        c = bs_call(1.0, K, mid)
        p = np.where(otm_put, c - 1.0 + K, c)   # put by parity
        up = p < price
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def random_grid(rng, T_top):
    """Up to 7 maturities, log-uniform in [max(0.1, T_top/4), T_top] on a grid of
    N_TOP steps over [0, T_top] (so >= 64 steps each), and 13 log-moneyness
    points per maturity, uniform in z.  Training and calibration are off-grid,
    like the queries."""
    lo = np.log(max(T_LO, T_top / 4) / T_top * N_TOP)
    ix = np.unique(np.clip(np.rint(np.exp(rng.uniform(lo, np.log(N_TOP), 40))), 1, N_TOP).astype(int))
    ix = np.sort(rng.choice(ix, size=min(7, len(ix)), replace=False))
    z = np.sort(rng.uniform(Z[0], Z[-1], (len(ix), len(Z))), axis=1)
    return ix, z


def label(theta, n_paths=20_000, seed=0, grid="fixed"):
    """theta = (H, eta, rho, xi) for the fixed grid, (H, eta, rho, xi, T_top) for random."""
    H, eta, rho, xi = theta[:4]
    if grid == "fixed":
        m = RoughBergomi(H=H, eta=eta, rho=rho, xi=xi, T=T_MAX, n_steps=N_STEPS)
    else:
        m = RoughBergomi(H=H, eta=eta, rho=rho, xi=xi, T=theta[4], n_steps=N_TOP)
    rng = np.random.default_rng(seed)
    if grid == "fixed":
        t_idx, zz = T_IDX, np.broadcast_to(Z, (len(T_IDX), len(Z)))
    else:
        t_idx, zz = random_grid(np.random.default_rng(seed + 7), theta[4])
    half = n_paths // 2
    n, dt = m.n_steps, m.T / m.n_steps
    e = rng.standard_normal((half, n, 2))
    e = np.concatenate([e, -e])                          # antithetic
    dW = e[..., 0] * np.sqrt(dt)
    # hybrid scheme with kappa = 1 (Bennedsen-Lunde-Pakkanen 2017): the first
    # lag integrates the singular kernel exactly, I_i = int (t_i - s)^(H-1/2) dW_s
    # over the last cell, jointly Gaussian with dW_i; older lags use optimal points.
    a_ = H - 0.5
    var_I, cov_I = dt ** (2 * H) / (2 * H), dt ** (H + 0.5) / (H + 0.5)
    c1 = cov_I / np.sqrt(dt)
    I = c1 * e[..., 0] + np.sqrt(var_I - c1 ** 2) * e[..., 1]
    w = m._kernel_weights().copy()
    if KAPPA:
        w[0] = 0.0
    G = np.zeros((n, n))
    for i in range(n):
        G[: i + 1, i] = w[: i + 1][::-1]
    Y = dW @ G + KAPPA * np.sqrt(2 * H) * I              # Y_1..Y_n
    varY = (w ** 2).cumsum() * dt + KAPPA * 2 * H * var_I  # exact variance of the scheme
    V = np.concatenate([np.full((n_paths, 1), xi), xi * np.exp(eta * Y - 0.5 * eta ** 2 * varY)], axis=1)
    Vl = V[:, :-1]
    a = np.cumsum(np.sqrt(Vl) * dW, axis=1)              # int sqrt(V) dW1
    q = np.cumsum(Vl * dt, axis=1)                       # int V dt
    iv, se = np.full((7, len(Z)), np.nan), np.full((7, len(Z)), np.nan)
    Ts = np.full(7, np.nan)
    for j, ix in enumerate(t_idx):
        T = Ts[j] = ix * dt
        A, Q = a[:, ix - 1], q[:, ix - 1]
        S1 = np.exp(rho * A - 0.5 * rho ** 2 * Q)
        s = np.sqrt((1 - rho ** 2) * Q)
        k = zz[j] * np.sqrt(xi * T)
        K = np.exp(k)
        c = bs_call(S1[:, None], K[None, :], s[:, None])
        pay = np.where(k[None, :] < 0, c - S1[:, None] + K[None, :], c)   # OTM side
        x = S1 - 1.0
        x2 = np.mean(x * x)
        beta = (pay * x[:, None]).mean(0) / x2 if x2 > 0 else 0.0
        adj = pay - beta * x[:, None]
        # antithetic pairs are dependent: stderr from pair means
        pm = 0.5 * (adj[:half] + adj[half:])
        p, sp = pm.mean(0), pm.std(0, ddof=1) / np.sqrt(half)
        tv = implied_total_vol(p, k)
        # delta-method stderr of the implied vol: dIV = dP / vega
        vega = np.exp(-0.5 * ((-k / tv) + 0.5 * tv) ** 2) / np.sqrt(2 * np.pi)  # dC/ds at F=1
        iv[j], se[j] = tv / np.sqrt(T), sp / np.maximum(vega, 1e-300) / np.sqrt(T)
    return iv, se, Ts, (zz if grid == "fixed" else np.pad(zz, ((0, 7 - len(zz)), (0, 0)), constant_values=np.nan))


def sample_thetas(n, seed):
    """Scrambled Sobol in (H, eta, rho, xi, log T_top), T_top in [T_LO, 2]."""
    from scipy.stats import qmc
    u = qmc.Sobol(5, scramble=True, seed=seed).random(n)
    lo = np.array([v[0] for v in BOX.values()]); hi = np.array([v[1] for v in BOX.values()])
    th = lo + (hi - lo) * u[:, :4]
    return np.column_stack([th, np.exp(np.log(T_LO) + u[:, 4] * np.log(T_MAX / T_LO))])


def _work(args):
    i, theta, n_paths, seed = args
    return (i,) + label(theta, n_paths, seed + i, grid="random")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--paths", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="surrogate/data_rbergomi.npz")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    th = sample_thetas(a.n, a.seed)
    IV = np.empty((a.n, 7, len(Z))); SE = np.empty_like(IV); TT = np.empty((a.n, 7)); ZZ = np.empty_like(IV)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for c, (i, iv, se, Ts, zz) in enumerate(pool.imap_unordered(_work, [(i, th[i], a.paths, a.seed * 10**6) for i in range(a.n)])):
            IV[i], SE[i], TT[i], ZZ[i] = iv, se, Ts, zz
            if c % 200 == 0:
                print(f"{c}/{a.n}  {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(a.out, theta=th, iv=IV, se=SE, T=TT, z=ZZ, t_range=np.array([T_LO, T_MAX]), z_range=np.array([Z[0], Z[-1]]),
                        box=np.array(list(BOX.values())), n_paths=a.paths, n_steps=N_TOP)
    print("saved", a.out, f"{time.time() - t0:.0f}s")

"""Labels for the v5 rough Bergomi surrogate (Dec 2026).

What changed from v4 (gen_data.py): v4 used the kappa = 0 Riemann-sum scheme with 256 steps.  That scheme
drops variance of order dt^(2H) in the first kernel cell, which biased out-of-the-money calls low by up to
about 1 vol point for small H.  v5 uses
  * the hybrid scheme with kappa = 1 (first cell exact, Bennedsen-Lunde-Pakkanen 2017), exact scheme variance,
  * 2,048 steps over the horizon (at least 512 for the shortest maturity of a set),
  * conditional (mixing) Monte Carlo, the martingale control variate and antithetic paths, as before,
  * several (rho, xi) pairs per simulated volatility path set: given the driver, A = int sqrt(V) dW and
    Q = int V dt fix the smile for every rho and xi.
Output format matches gen_data.py.  Work is saved in parts, so an interrupted run resumes.

    python surrogate/gen_data5.py --n 6144 --combos 3 --paths 20000 --seed 51 --out surrogate/data_train5.npz
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import fft
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from gen_data import bs_call, implied_total_vol  # noqa: E402

BOX = {"H": (0.02, 0.45), "eta": (0.5, 4.0), "rho": (-0.95, 0.5), "xi": (0.01, 0.36)}
T_LO, T_MAX, N, NT, Z_LO, Z_HI, NZ = 1.0 / 52, 2.0, 2048, 7, -3.0, 3.0, 15
_lib = None


def lib():
    global _lib
    if _lib is None:
        so = os.path.join(HERE, "path_sums.so")
        if not os.path.exists(so):
            subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so,
                                   os.path.join(HERE, "path_sums.c"), "-lm"])
        _lib = ctypes.CDLL(so)
        f, d = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float32, np.float64))
        _lib.path_sums.argtypes = [f, f, f, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
                                   np.ctypeslib.ndpointer(np.int32, flags="C"), ctypes.c_int, d, d]
    return _lib


def sums(H, eta, n, ix, half, rng):
    """A = int sqrt(V) dW and Q = int V ds up to grid indices ix, unit horizon, V_0 = 1, for 2*half antithetic
    paths. ``eta`` is eta * T^H (exact time scaling)."""
    dt, a = 1.0 / n, H - 0.5
    k = np.arange(1, n + 1.0)
    w = np.sqrt(2 * H) * (((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a) * dt) ** a
    c, v = np.sqrt(2 * H) * dt ** (a + 1) / (a + 1), dt ** (2 * H)      # cov(first cell, dW), var(first cell)
    w[0] = c / dt
    resid = np.sqrt(max(v - c * c / dt, 0.0))
    var = v + np.concatenate([[0.0], (w[1:] ** 2).cumsum()]) * dt
    dW = rng.standard_normal((half, n), dtype=np.float32) * np.float32(np.sqrt(dt))
    m = fft.next_fast_len(2 * n - 1, True)
    Y = fft.irfft(fft.rfft(dW, m, axis=1) * fft.rfft(w.astype(np.float32), m), m, axis=1)[:, :n]
    Y = np.ascontiguousarray(Y, dtype=np.float32) + np.float32(resid) * rng.standard_normal((half, n), dtype=np.float32)
    ix = np.asarray(ix, np.int32)
    A, Q = np.empty((2 * half, len(ix))), np.empty((2 * half, len(ix)))
    lib().path_sums(Y, dW, (0.5 * eta ** 2 * var).astype(np.float32), eta, dt, half, n, ix, len(ix), A, Q)
    return A, Q


class Acc:
    """Running regression on the martingale control x = S1 - 1, from antithetic pair means."""
    def __init__(self, nz):
        self.n, self.p, self.pp, self.x, self.xx, self.px = 0, np.zeros(nz), np.zeros(nz), 0.0, 0.0, np.zeros(nz)

    def add(self, A, Q, rho, K, k):
        h = len(A) // 2
        S = np.exp(rho * A - 0.5 * rho ** 2 * Q)
        c = bs_call(S[:, None], K, np.sqrt((1 - rho ** 2) * Q)[:, None])
        pay = np.where(k < 0, c - S[:, None] + K, c)
        p, x = 0.5 * (pay[:h] + pay[h:]), 0.5 * (S[:h] + S[h:]) - 1.0
        self.n += h; self.p += p.sum(0); self.pp += (p * p).sum(0); self.x += x.sum(); self.xx += x @ x; self.px += x @ p

    def result(self, k, T):
        n, mp, mx = self.n, self.p / self.n, self.x / self.n
        vx, cov = self.xx / n - mx * mx, self.px / n - mp * mx
        b = cov / vx if vx > 0 else 0.0
        price = mp - b * mx
        se = np.sqrt(np.maximum(self.pp / n - mp * mp - b * cov, 0.0) / n)
        tv = implied_total_vol(price, k)
        vega = np.exp(-0.5 * ((-k / tv) + 0.5 * tv) ** 2) / np.sqrt(2 * np.pi)
        return tv / np.sqrt(T), se / np.maximum(vega, 1e-300) / np.sqrt(T)


def label_set(args):
    i, th, combos, paths, seed = args       # th = (H, eta, T_top); combos: (rho, xi) pairs
    H, eta, Tt = th
    g, rng = np.random.default_rng([seed, i, 7]), np.random.default_rng([seed, i])
    lo = np.log(max(T_LO, Tt / 4) / Tt * N)
    ix = np.unique(np.clip(np.ceil(np.exp(g.uniform(lo, np.log(N), 40))), 1, N).astype(int))
    ix = np.sort(g.choice(ix, size=min(NT, len(ix)), replace=False))
    nc, nt = len(combos), len(ix)
    z = np.sort(g.uniform(Z_LO, Z_HI, (nc, nt, NZ)), axis=2)
    Ts = ix / N * Tt
    acc = [[Acc(NZ) for _ in ix] for _ in combos]
    half = 2500
    for _ in range(max(1, paths // (2 * half))):
        A, Q = sums(H, eta * Tt ** H, N, ix, half, rng)
        for c, (rho, xi) in enumerate(combos):
            v = xi * Tt
            for j in range(nt):
                k = z[c, j] * np.sqrt(xi * Ts[j])
                acc[c][j].add(A[:, j] * np.sqrt(v), Q[:, j] * v, rho, np.exp(k), k)
    IV, SE = np.full((nc, NT, NZ), np.nan), np.full((nc, NT, NZ), np.nan)
    TT, ZZ = np.full((nc, NT), np.nan), np.full((nc, NT, NZ), np.nan)
    for c, (rho, xi) in enumerate(combos):
        for j in range(nt):
            IV[c, j], SE[c, j] = acc[c][j].result(z[c, j] * np.sqrt(xi * Ts[j]), Ts[j])
        TT[c, :nt], ZZ[c, :nt] = Ts, z[c]
    return i, IV, SE, TT, ZZ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6144, help="volatility path sets")
    ap.add_argument("--combos", type=int, default=3, help="(rho, xi) pairs per path set")
    ap.add_argument("--paths", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    lib()
    u = qmc.Sobol(3 + 2 * a.combos, scramble=True, seed=a.seed).random(a.n)
    s = lambda v, k: BOX[k][0] + (BOX[k][1] - BOX[k][0]) * v
    base = np.column_stack([s(u[:, 0], "H"), s(u[:, 1], "eta"), np.exp(np.log(T_LO) + u[:, 2] * np.log(T_MAX / T_LO))])
    pairs = np.stack([np.column_stack([s(u[:, 3 + 2 * c], "rho"), s(u[:, 4 + 2 * c], "xi")]) for c in range(a.combos)], 1)
    part, res, t0 = a.out + ".part.npz", {}, time.time()
    if os.path.exists(part):
        d = np.load(part); res = {int(i): tuple(d[x][q] for x in ("iv", "se", "T", "z")) for q, i in enumerate(d["i"])}

    def dump():
        ii = sorted(res)
        np.savez(a.out + ".tmp.npz", i=ii, **{x: np.stack([res[i][q] for i in ii]) for q, x in enumerate(("iv", "se", "T", "z"))})
        os.replace(a.out + ".tmp.npz", part)
    todo = [(i, base[i], pairs[i], a.paths, a.seed) for i in range(a.n) if i not in res]
    with Pool(a.procs) as pool:
        for c, (i, *r) in enumerate(pool.imap_unordered(label_set, todo), 1):
            res[i] = r
            if c % 128 == 0:
                dump(); print(f"{len(res)}/{a.n}  {time.time() - t0:.0f}s", flush=True)
    IV, SE, TT, ZZ = (np.concatenate([res[i][q] for i in range(a.n)]) for q in range(4))
    th = np.column_stack([np.repeat(base[:, 0], a.combos), np.repeat(base[:, 1], a.combos), pairs[..., 0].ravel(),
                          pairs[..., 1].ravel(), np.repeat(base[:, 2], a.combos)])
    np.savez_compressed(a.out, theta=th, iv=IV, se=SE, T=TT, z=ZZ, t_range=np.array([T_LO, T_MAX]), z_range=np.array([Z_LO, Z_HI]),
                        box=np.array(list(BOX.values())), n_paths=a.paths, n_steps=N, combos=a.combos)
    print("saved", a.out, f"{time.time() - t0:.0f}s", flush=True)

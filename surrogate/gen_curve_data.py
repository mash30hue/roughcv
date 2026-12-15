"""Training data for the forward-curve rough Bergomi surrogate (drafted by Gemini G20, checked by Claude).

Curve on [0, T]: 4 equal buckets, xi_j = xibar * r_j with mean(r) = 1, so int_0^T xi0 = xibar T exactly.
Shape u = (s1, s2, s3, -(s1+s2+s3)), s ~ Sobol on [-0.8, 0.8]^3, r = e^u / mean(e^u); every 10th set flat.
Labels: conditional MC (roughcv.audit.mc_smile, 256 steps, antithetic, martingale control variate).
Resumable: partial results are saved every 500 sets to <out>.partial.npz.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats.qmc import Sobol

BOX = np.array([[0.02, 0.45], [0.5, 4.0], [-0.95, 0.5], [0.01, 0.36]])   # H, eta, rho, xibar
T_RANGE = np.array([1.0 / 52, 2.0])
Z = np.linspace(-3.0, 3.0, 15)
SE_MAX = 0.01


def sample(n, seed):
    u = Sobol(d=8, scramble=True, seed=seed).random(n)
    th = np.empty((n, 5))
    th[:, :4] = BOX[:, 0] + u[:, :4] * (BOX[:, 1] - BOX[:, 0])
    th[:, 4] = np.exp(np.log(T_RANGE[0]) + u[:, 4] * np.log(T_RANGE[1] / T_RANGE[0]))
    s = (2 * u[:, 5:] - 1) * 0.8
    s[::10] = 0.0
    e = np.exp(np.column_stack([s, -s.sum(1)]))
    return th, e / e.mean(1, keepdims=True)


def one(task):
    i, th, r, paths, seed = task
    from roughcv.audit import mc_smile
    H, eta, rho, xb, T = map(float, th)
    xi_fn = lambda t: xb * r[min(int(4 * t / T), 3)]
    iv, se = mc_smile(H, eta, rho, xi_fn, T, np.exp(Z * np.sqrt(xb * T)), n_paths=paths, n_steps=256, seed=seed)
    return i, iv, se, np.isfinite(iv) & np.isfinite(se) & (iv > 0) & (se <= SE_MAX)


def save(path, **a):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **a)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--paths", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    part = Path(str(out) + ".partial.npz")
    th, shape = sample(a.n, a.seed)
    iv = np.full((a.n, Z.size), np.nan)
    se = np.full((a.n, Z.size), np.nan)
    mask = np.zeros((a.n, Z.size), bool)
    done = np.zeros(a.n, bool)
    if part.exists():
        c = np.load(part)
        if c["theta"].shape != th.shape or not np.allclose(c["theta"], th):
            raise ValueError("partial file does not match --n/--seed")
        iv[:], se[:], mask[:], done[:] = c["iv"], c["se"], c["mask"], c["done"]
        print(f"resumed {done.sum()}/{a.n}", flush=True)
    meta = dict(z=Z, box=BOX, t_range=T_RANGE, z_range=np.array([Z[0], Z[-1]]))
    todo = [(i, th[i], shape[i], a.paths, a.seed * 1_000_003 + i) for i in range(a.n) if not done[i]]
    t0, n_done = time.perf_counter(), int(done.sum())
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for i, v, s, m in pool.imap_unordered(one, todo, chunksize=2):
            iv[i], se[i], mask[i], done[i] = v, s, m, True
            n_done += 1
            if n_done % 50 == 0:
                print(f"{n_done}/{a.n}  {time.perf_counter() - t0:.0f}s", flush=True)
            if n_done % 500 == 0:
                save(part, theta=th, shape=shape, iv=iv, se=se, mask=mask, done=done, **meta)
    save(out, theta=th, shape=shape, iv=iv, se=se, mask=mask, **meta)
    part.unlink(missing_ok=True)
    print(f"done {a.n} sets in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

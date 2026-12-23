"""Labels for the v2 forward-curve surrogate, same simulation as gen_data5.py (hybrid kappa = 1, 2,048 steps).

xi0(t) is constant on 4 equal buckets of [0, T], so with unit-variance path sums per bucket
A = sum_j sqrt(xi_j) dA_j and Q = sum_j xi_j dQ_j: one path set prices any number of curves.
Shapes and output format as in gen_curve_data.py (every 10th row flat)."""
import argparse, os, sys, time
from multiprocessing import Pool
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import qmc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_data5 import Acc, BOX, N, T_LO, T_MAX, lib, sums  # noqa: E402

Z = np.linspace(-3.0, 3.0, 15)
IX = [N // 4, N // 2, 3 * N // 4, N]


def one(a):
    i, H, eta, T, rows, paths, seed = a
    rng = np.random.default_rng([seed, i])
    acc = [Acc(len(Z)) for _ in rows]
    for _ in range(max(1, paths // 5000)):
        A, Q = sums(H, eta * T ** H, N, IX, 2500, rng)
        dA, dQ = np.diff(A, axis=1, prepend=0.0), np.diff(Q, axis=1, prepend=0.0)
        for c, (rho, xb, r) in enumerate(rows):
            k = Z * np.sqrt(xb * T)
            acc[c].add(dA @ np.sqrt(xb * T * r), dQ @ (xb * T * r), rho, np.exp(k), k)
    out = [q.result(Z * np.sqrt(xb * T), T) for q, (_, xb, _) in zip(acc, rows)]
    return i, np.array([o[0] for o in out]), np.array([o[1] for o in out])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048); ap.add_argument("--combos", type=int, default=4)
    ap.add_argument("--paths", type=int, default=20000); ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); lib()
    s = lambda v, k: BOX[k][0] + (BOX[k][1] - BOX[k][0]) * v
    u = qmc.Sobol(3 + 5 * a.combos, scramble=True, seed=a.seed).random(a.n)
    H, eta, T = s(u[:, 0], "H"), s(u[:, 1], "eta"), np.exp(np.log(T_LO) + u[:, 2] * np.log(T_MAX / T_LO))
    v = u[:, 3:].reshape(a.n * a.combos, 5)
    rho, xb, sh = s(v[:, 0], "rho"), s(v[:, 1], "xi"), (2 * v[:, 2:] - 1) * 0.8
    sh[::10] = 0.0
    e = np.exp(np.column_stack([sh, -sh.sum(1)])); r = e / e.mean(1, keepdims=True)
    m, C = a.n * a.combos, a.combos
    iv, se, t0 = np.empty((m, len(Z))), np.empty((m, len(Z))), time.time()
    jobs = [(i, H[i], eta[i], T[i], [(rho[j], xb[j], r[j]) for j in range(i * C, i * C + C)], a.paths, a.seed) for i in range(a.n)]
    with Pool(os.cpu_count()) as p:
        for q, (i, x, y) in enumerate(p.imap_unordered(one, jobs), 1):
            iv[i * C:i * C + C], se[i * C:i * C + C] = x, y
            if q % 256 == 0: print(f"{q}/{a.n} {time.time() - t0:.0f}s", flush=True)
    th = np.column_stack([np.repeat(H, C), np.repeat(eta, C), rho, xb, np.repeat(T, C)])
    np.savez_compressed(a.out, theta=th, shape=r, iv=iv, se=se, mask=np.isfinite(iv) & (iv > 0) & (se <= 0.01), z=Z,
                        box=np.array(list(BOX.values())), t_range=np.array([T_LO, T_MAX]), z_range=np.array([Z[0], Z[-1]]))
    print("saved", a.out, f"{time.time() - t0:.0f}s", flush=True)

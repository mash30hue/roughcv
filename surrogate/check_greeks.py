"""Check the AI model's d iv / d(H, eta, rho) (fixed z, xi, T) against Monte Carlo bump-and-reprice with
common random numbers, on the accurate labels of gen_data5.py (hybrid scheme, 2,048 steps).

    python surrogate/check_greeks.py [parameter sets=48] [paths=100000]
Writes surrogate/greeks_check.npy, which benchmarks/run.py picks up."""
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.surrogate import default  # noqa: E402
from surrogate.gen_data5 import label_set, lib  # noqa: E402

BUMP = {0: 0.01, 1: 0.05, 2: 0.02}
SEED = 9091


def work(a):
    i, th, paths = a                      # th = (H, eta, rho, xi, T_top)
    out = []
    for j, h in BUMP.items():
        iv = []
        for s in (1, -1):
            t = th.copy(); t[j] += s * h
            _, IV, SE, TT, ZZ = label_set((i, (t[0], t[1], t[4]), [(t[2], t[3])], paths, SEED))
            iv.append(IV[0])
        out.append((iv[0] - iv[1]) / (2 * h))
    return np.array(out), TT[0], ZZ[0]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    paths = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    lib()
    lo, hi = np.array([0.03, 0.55, -0.9, 0.01, 0.15]), np.array([0.43, 2.9, 0.4, 0.3, 2.0])
    TH = lo + (hi - lo) * np.random.default_rng(SEED).random((n, 5))
    sg, rows, t0 = default(), [], time.time()
    with Pool(os.cpu_count()) as p:
        for th, (G, TT, ZZ) in zip(TH, p.imap(work, [(i, th, paths) for i, th in enumerate(TH)])):
            for a, T in enumerate(TT):
                if not np.isfinite(T) or T < 0.1:
                    continue
                ok = np.isfinite(G[:, a]).all(0) & (ZZ[a] >= sg.z_range[0]) & (ZZ[a] <= sg.z_range[1])
                X = np.array([[*th[:4], T, z] for z in ZZ[a][ok]])
                if len(X):
                    g = sg.predict_grad(X)[2]
                    rows += [[u[0], m[0], u[1], m[1], u[2], m[2]] for u, m in zip(g, G[:, a, ok].T)]
    R = np.array(rows)
    print(f"{n} parameter sets, {len(R)} points, {paths} paths, {time.time() - t0:.0f} s")
    for nm, c in zip(("dH", "deta", "drho"), (0, 2, 4)):
        s, m = R[:, c], R[:, c + 1]
        print(f"d iv/{nm:5s} corr {np.corrcoef(s, m)[0, 1]:.4f}  median |diff| / median |MC| {np.median(abs(s - m)) / np.median(abs(m)):.3f}")
    np.save(os.path.join(os.path.dirname(__file__), "greeks_check.npy"), R)

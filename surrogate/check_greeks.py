"""Check surrogate sensitivities d iv / d(H, eta, rho) (fixed z, xi, T) against
Monte Carlo bump-and-reprice with common random numbers."""
import os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surrogate.gen_data import label  # noqa
from roughcv.surrogate import Surrogate  # noqa

BUMP = {0: 0.01, 1: 0.05, 2: 0.02}
N = int(os.environ.get("NPATHS", 100_000))

def work(args):
    i, th = args
    out = {}
    base = label(th, N, seed=1000 + i, grid="random")
    for j, h in BUMP.items():
        tp, tm = th.copy(), th.copy(); tp[j] += h; tm[j] -= h
        ivp = label(tp, N, seed=1000 + i, grid="random")[0]
        ivm = label(tm, N, seed=1000 + i, grid="random")[0]
        out[j] = (ivp - ivm) / (2 * h)
    return i, base, out

if __name__ == "__main__":
    d = np.load("surrogate/data_test_hp.npz")
    rng = np.random.default_rng(5)
    box = d["box"]
    idx = [k for k in rng.permutation(len(d["theta"])) if all(box[j][0] + BUMP[j] <= d["theta"][k][j] <= box[j][1] - BUMP[j] for j in BUMP)][: int(os.environ.get("NTH", 16))]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        res = p.map(work, [(i, d["theta"][k].copy()) for i, k in enumerate(idx)])
    sg = Surrogate()
    rows = []
    for (i, (iv, se, Ts, zz), out), k in zip(res, idx):
        th = d["theta"][k]
        for a in range(7):
            if np.isnan(Ts[a]) or Ts[a] < 0.1: continue
            for b in range(zz.shape[1]):
                X = np.array([[*th[:4], Ts[a], zz[a, b]]])
                if not (sg.z_range[0] <= X[0, 5] <= sg.z_range[1]): continue
                g = sg.predict_grad(X)[2][0]
                rows.append([g[0], out[0][a, b], g[1], out[1][a, b], g[2], out[2][a, b]])
    R = np.array(rows)
    print(f"{len(idx)} parameter sets, {len(R)} (T, K) points, {N} paths, {time.time() - t0:.0f} s")
    for n, c in zip(("d iv/dH", "d iv/deta", "d iv/drho"), (0, 2, 4)):
        s, m = R[:, c], R[:, c + 1]
        ok = np.isfinite(m)
        s, m = s[ok], m[ok]
        corr = np.corrcoef(s, m)[0, 1]
        rel = np.median(np.abs(s - m)) / np.median(np.abs(m))
        print(f"{n:10s} corr {corr:.4f}  median |surrogate - MC| / median |MC| = {rel:.3f}  "
              f"median |MC| {np.median(np.abs(m)):.4f}")
    np.save("surrogate/greeks_check.npy", R)

"""Parameter recovery: calibrate to high-precision Monte Carlo smiles (hybrid scheme, 2,048 steps,
independent of training) and compare fitted (H, eta, rho, xi) with the truth."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.calibrate import calibrate  # noqa

d = np.load("surrogate/data_test5.npz")
n = int(os.environ.get("N", 60))
mode = os.environ.get("MATS", "all")
rng = np.random.default_rng(3)
errs, cover, times, rmse, cov_H = [], [], [], [], []
for k in rng.permutation(len(d["theta"]))[:n]:
    th = d["theta"][k]
    q = []
    for a in range(7):
        T = d["T"][k, a]
        if not np.isfinite(T) or T < 0.1: continue
        for b in range(d["z"].shape[2]):
            z = d["z"][k, a, b]
            if not np.isfinite(z): continue
            q.append({"T": float(T), "K": float(np.exp(z * np.sqrt(th[3] * T))), "iv": float(d["iv"][k, a, b])})
    Ts = sorted({x["T"] for x in q})
    if mode == "one": q = [x for x in q if x["T"] == Ts[-1]]
    if mode == "three": keep = {Ts[0], Ts[len(Ts) // 2], Ts[-1]}; q = [x for x in q if x["T"] in keep]
    t0 = time.perf_counter()
    try:
        r = calibrate(q, xi_mode="flat")
    except ValueError as e:
        print("skip", e); continue
    times.append(time.perf_counter() - t0)
    p = r["params"]
    errs.append([p["H"] - th[0], p["eta"] - th[1], p["rho"] - th[2], p["xi"] / th[3] - 1])
    lo, hi = r["H_interval95"] or (np.nan, np.nan)
    cover.append(lo - 1e-9 <= th[0] <= hi + 1e-9)
    rmse.append(r["rmse_vol_pts"])
E = np.abs(np.array(errs))
print(f"{len(E)} fits, maturities={mode}; fit time median {1000*np.median(times):.0f} ms, max {1000*np.max(times):.0f} ms")
print(f"fit RMSE vol pts: median {np.median(rmse):.3f}, p95 {np.percentile(rmse, 95):.3f}")
for i, nm in enumerate(["H", "eta", "rho", "xi (rel)"]):
    print(f"  |{nm} error|: median {np.median(E[:, i]):.4f}  p90 {np.percentile(E[:, i], 90):.4f}  max {E[:, i].max():.4f}")
print(f"  truth H inside the 95% profile interval: {100*np.mean(cover):.0f}%")

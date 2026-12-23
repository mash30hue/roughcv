"""Curve calibration check: one synthetic surface with a sloped forward variance, priced by hybrid-scheme Monte Carlo."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.audit import mc_smile  # noqa: E402
from roughcv.calibrate_curve import calibrate_curve  # noqa: E402

H, eta, rho = 0.12, 1.8, -0.75
Ts, lev = np.array([0.1, 0.25, 0.5, 1.0]), np.array([0.02, 0.035, 0.05, 0.06])
rows = []
for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    q = []
    for T in Ts:
        t = Ts[Ts <= T]; x = lev[: len(t)]
        w = float(np.sum(x * np.diff(t, prepend=0.0)))
        K = np.exp(np.linspace(-2, 1.5, 11) * np.sqrt(w))
        iv, se = mc_smile(H, eta, rho, lambda s: lev[min(np.searchsorted(Ts, s, side="right"), 3)], float(T), K, n_paths=100_000, seed=100 + seed)
        q += [{"T": float(T), "K": float(k), "iv": float(v), "spread": 0.001} for k, v in zip(K, iv)]
    for ex in (False, True):
        r = calibrate_curve(q, exact=ex, seed=seed)
        p = r["params"]
        rows.append([ex, p["H"], p["eta"], p["rho"], r["rmse_vol_pts"]])
        print(seed, "exact" if ex else "flat ", [round(float(v), 4) for v in rows[-1][1:]], flush=True)
R = np.array(rows, float)
for ex in (0, 1):
    print("exact" if ex else "flat ", "median", np.round(np.median(R[R[:, 0] == ex, 1:], 0), 4))

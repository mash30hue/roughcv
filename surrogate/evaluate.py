"""Accuracy and error-bar coverage of the surrogate on an independent test set
(different parameter vectors and Monte Carlo seeds from training/calibration)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.surrogate import Surrogate  # noqa: E402
from surrogate.train import rows  # noqa: E402

d = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else "surrogate/data_test.npz"))
X, y, se = rows(d, np.arange(len(d["theta"])))
sg = Surrogate(sys.argv[2]) if len(sys.argv) > 2 else Surrogate()
keep = (X[:, 4] >= sg.t_range[0]) & (X[:, 5] >= sg.z_range[0]) & (X[:, 5] <= sg.z_range[1])   # served domain only
X, y, se = X[keep], y[keep], se[keep]
t0 = time.perf_counter(); m, s = sg.predict_rows(X); dt = time.perf_counter() - t0
err = np.abs(y - m) * 100
print(f"test rows {len(y)} from {len(d['theta'])} parameter sets; predict {1e6 * dt / len(y):.2f} us/row")
print(f"abs error vol pts: median {np.median(err):.3f}  p95 {np.percentile(err, 95):.3f}  p99 {np.percentile(err, 99):.3f}  max {err.max():.3f}")
print(f"label MC noise vol pts: median {100 * np.median(se):.3f}")
for lv in (68, 95, 99):
    hw = sg.half_width(X, s, lv)
    cov = np.mean(np.abs(y - m) <= hw)
    w = 100 * np.median(hw)
    print(f"{lv}% band: coverage {100 * cov:.1f}%  median half-width {w:.3f} vol pts")
# by region
T, z = X[:, 4], X[:, 5]
for name, mask in [("T<0.3", T < 0.3), ("T>=0.3", T >= 0.3), ("z<-1.5 (deep OTM put)", z < -1.5),
                   ("|z|<=1", np.abs(z) <= 1), ("T in [0.1,0.3]", (T >= 0.1) & (T < 0.3)), ("z>1.2 (OTM call)", z > 1.2), ("H<0.1", X[:, 0] < 0.1), ("T<0.1 (short)", T < 0.1), ("rho>0", X[:, 2] > 0), ("rho<=0", X[:, 2] <= 0)]:
    cov = np.mean(np.abs(y - m)[mask] <= sg.half_width(X, s, 95)[mask])
    print(f"  {name:24s} median err {np.median(err[mask]):.3f}  p95 {np.percentile(err[mask], 95):.3f}  95% cov {100 * cov:.1f}%")

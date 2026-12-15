"""Accuracy of the forward-curve surrogate on an independent high-path test set.
Usage: python surrogate/eval_curve.py surrogate/data_curve_test.npz [roughcv/data/rbergomi_curve_surrogate.npz]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.surrogate import bins  # noqa: E402
from roughcv.surrogate_curve import CurveSurrogate  # noqa: E402
from train_curve import rows  # noqa: E402

d = dict(np.load(sys.argv[1]))
sg = CurveSurrogate(*(sys.argv[2:3] or []))
X, C, y, se, g = rows(d)
m, s = sg.predict_rows(X, C)
mf, _ = sg.base.predict_rows(X)
b = bins(X, sg.base.z_bins)
err, errf = np.abs(y - m) * 100, np.abs(y - mf) * 100
curved = np.abs(C).max(1) > 0.05
print(f"test rows {len(y)} from {len(np.unique(g))} sets; label noise median {100 * np.median(se):.4f} vol pts")
print(f"curve model: median {np.median(err):.4f}  p95 {np.percentile(err, 95):.4f}  max {err.max():.4f} vol pts")
print(f"flat model at the same variance-swap level: median {np.median(errf):.4f}  p95 {np.percentile(errf, 95):.4f}")
print(f"non-flat curves only: curve model median {np.median(err[curved]):.4f} p95 {np.percentile(err[curved], 95):.4f}"
      f" | flat {np.median(errf[curved]):.4f} p95 {np.percentile(errf[curved], 95):.4f}")
for lv in (68, 95, 99):
    half = sg.q[lv][b] * (s + sg.eps)
    print(f"{lv}% band coverage {100 * np.mean(np.abs(y - m) <= half):.1f}%  median half-width {100 * np.median(half):.4f}")

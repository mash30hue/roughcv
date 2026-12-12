"""Re-calibrate the conformal bands on a high-precision calibration set.

Calibrating on the 20k-path training-style labels gives valid but loose bands,
because the residuals then include label noise (95% bands covered 99.5% of
200k-path test labels).  Calibrating on 200k-path labels (noise ~0.016 vol
pts) gives bands that match their nominal level.  Mondrian bins and the
finite-sample correction counted in parameter vectors as in train.py.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.surrogate import DEFAULT, Surrogate, bins  # noqa: E402
from surrogate.train import rows  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "surrogate/data_cal_hp.npz"
d = dict(np.load(path))
X, y, se, g = rows(d, np.arange(len(d["theta"])), groups=True)
keep = X[:, 4] >= 0.1
X, y, g = X[keep], y[keep], g[keep]
sg = Surrogate(DEFAULT, calibrated=False)
m, s = sg.predict_rows(X)
sc, b = np.abs(y - m) / (s + sg.eps), bins(X)
out = dict(np.load(DEFAULT))
for lev in (0.68, 0.95, 0.99):
    qs = []
    for k in range(6):
        mk = b == k
        ng = len(np.unique(g[mk]))
        L = min(1.0, math.ceil((ng + 1) * lev) / ng)
        srt = np.sort(sc[mk])
        qs.append(float(srt[min(len(srt), math.ceil(len(srt) * L)) - 1]))
    out[f"q{int(lev * 100)}"] = np.array(qs)
    print(f"q{int(lev * 100)}", np.round(qs, 3), "groups per bin", [len(np.unique(g[b == k])) for k in range(6)])
out["calibration"] = np.array(f"{len(d['theta'])} parameter sets, {int(d['n_paths'])} paths")
np.savez_compressed(DEFAULT, **out)
print("written", DEFAULT)

"""Coverage test for roughcv.bayes.posterior: synthetic smiles from known parameters plus quote noise;
count how often the true parameter lies inside the posterior 90% interval (target about 90%)."""
import math
import sys

import numpy as np

sys.path.insert(0, ".")
from roughcv.bayes import posterior  # noqa: E402
from roughcv.surrogate import default  # noqa: E402

sg = default()
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 11)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
hits, widths = {k: 0 for k in ("H", "eta", "rho", "xi")}, {k: [] for k in ("H", "eta", "rho", "xi")}
for i in range(n):
    true = dict(H=rng.uniform(0.06, 0.35), eta=rng.uniform(0.8, 2.5), rho=rng.uniform(-0.9, -0.2), xi=rng.uniform(0.02, 0.1))
    quotes = []
    for T in (0.25, 0.5, 1.0):
        K = np.exp(np.linspace(-1.5, 1.2, 9) * math.sqrt(true["xi"] * T))
        iv = sg.price(true["H"], true["eta"], true["rho"], true["xi"], T, K)["iv"]
        quotes += [{"T": T, "K": float(k), "iv": float(v + rng.normal(0, 0.003)), "spread": 0.003} for k, v in zip(K, iv)]
    out = posterior(quotes, seed=i)
    for k in hits:
        a, b = out["params_90"][k]
        hits[k] += a <= true[k] <= b
        widths[k].append(b - a)
    print(i, {k: round(out["params_median"][k], 3) for k in hits}, {k: round(v, 3) for k, v in true.items()},
          f"acc {out['acceptance']:.2f} ess {out['ess_H']:.0f} {out['fit_ms']:.0f} ms", flush=True)
print("coverage of 90% intervals:", {k: f"{100 * v / n:.0f}%" for k, v in hits.items()},
      "median widths:", {k: round(float(np.median(v)), 4) for k, v in widths.items()})

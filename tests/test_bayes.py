import math

import numpy as np

from roughcv.bayes import posterior
from roughcv.surrogate import default


def test_posterior_covers_truth_and_is_sane():
    sg = default()
    true = dict(H=0.12, eta=1.7, rho=-0.7, xi=0.045)
    rng = np.random.default_rng(3)
    quotes = []
    for T in (0.25, 0.5, 1.0):
        K = np.exp(np.linspace(-1.5, 1.2, 9) * math.sqrt(true["xi"] * T))
        iv = sg.price(true["H"], true["eta"], true["rho"], true["xi"], T, K)["iv"]
        quotes += [{"T": T, "K": float(k), "iv": float(v + rng.normal(0, 0.001)), "spread": 0.003} for k, v in zip(K, iv)]
    out = posterior(quotes, n_steps=3000, burn=750)
    for k, v in true.items():
        a, b = out["params_90"][k]
        assert a <= v <= b, (k, a, v, b)
    assert 0.1 < out["acceptance"] < 0.6
    assert len(out["draws"]) == 200 and len(out["smile_band90"]) == 27
    assert all(s["iv_05"] <= s["iv_50"] <= s["iv_95"] for s in out["smile_band90"])

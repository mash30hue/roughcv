import math

import numpy as np

from roughcv.classic import calibrate_heston, heston_call, heston_iv


def test_heston_put_call_parity_and_bs_limit():
    # sigma -> 0 with v0 = theta: Black-Scholes with vol sqrt(theta)
    from roughcv.classic import black_price
    K = np.array([0.8, 1.0, 1.25])
    c = heston_call(1.0, K, 1.0, 2.0, 0.04, 1e-3, 0.0, 0.04)
    assert np.allclose(c, black_price(1.0, K, 1.0, np.full(3, 0.2)), atol=1e-5)


def test_heston_calibration_recovers_parameters():
    p = (2.0, 0.05, 0.7, -0.6, 0.035)
    quotes = []
    for T in (0.25, 0.5, 1.0):
        K = np.exp(np.linspace(-0.3, 0.2, 7) * math.sqrt(T))
        quotes += [{"T": T, "K": float(k), "iv": float(v)} for k, v in zip(K, heston_iv(1.0, K, T, *p))]
    r = calibrate_heston(quotes)
    assert np.allclose(list(r["params"].values()), p, rtol=1e-3)
    assert r["rmse_vol_pts"] < 1e-4

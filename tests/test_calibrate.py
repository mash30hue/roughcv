import math

import numpy as np
import pytest

from roughcv.calibrate import black_iv, calibrate
from roughcv.surrogate import default


def _quotes(H=0.12, eta=1.6, rho=-0.75, xi=0.05, mats=(0.25, 0.5, 1.0), S0=100.0, r=0.02, as_price=False):
    sg = default()
    out = []
    for T in mats:
        F = S0 * math.exp(r * T)
        K = F * np.exp(np.linspace(-1.2, 0.9, 9) * math.sqrt(xi * T))
        p = sg.price(H, eta, rho, xi, T, K, S0=S0, r=r, kind="put")
        for k, iv, pr in zip(K, p["iv"], p["price"]):
            out.append({"T": T, "K": float(k), **({"price": float(pr), "kind": "put"} if as_price else {"iv": float(iv)})})
    return out


def test_black_iv_roundtrip():
    from scipy.special import ndtr
    F, K, T, s = 100.0, np.array([80.0, 100.0, 125.0]), 0.5, np.array([0.3, 0.2, 0.25])
    v = s * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    c = F * ndtr(d1) - K * ndtr(d1 - v)
    assert np.allclose(black_iv(c * 0.99, F, K, T, df=0.99), s, atol=1e-8)
    assert np.allclose(black_iv((c - F + K) * 0.99, F, K, T, df=0.99, kind="put"), s, atol=1e-8)


@pytest.mark.parametrize("as_price", [False, True])
def test_recovers_parameters_from_model_smiles(as_price):
    r = calibrate(_quotes(as_price=as_price), S0=100.0, r=0.02)
    p = r["params"]
    assert abs(p["H"] - 0.12) < 0.01 and abs(p["eta"] - 1.6) < 0.05
    assert abs(p["rho"] + 0.75) < 0.01 and abs(p["xi"] / 0.05 - 1) < 0.01
    assert r["rmse_vol_pts"] < 0.02
    lo, hi = r["H_interval95"]
    assert lo <= 0.12 <= hi
    assert r["n_quotes_used"] == 27 and not r["on_edge"]


def test_single_maturity_warns_and_excludes_bad_quotes():
    q = _quotes(mats=(0.5,))
    q.append({"T": 0.01, "K": 100.0, "iv": 0.2})        # maturity too short (< 1 week)
    q.append({"T": 0.5, "K": 400.0, "iv": 0.5})         # far out of the money
    r = calibrate(q, S0=100.0, r=0.02)
    assert any("one maturity" in w for w in r["warnings"])
    excl = [x for x in r["quotes"] if "excluded" in x]
    assert len(excl) == 2


def test_per_maturity_xi():
    r = calibrate(_quotes(), S0=100.0, r=0.02, xi_mode="per_maturity", profile=False)
    assert set(r["params"]["xi"]) == {"0.25", "0.5", "1"}
    assert all(abs(v / 0.05 - 1) < 0.02 for v in r["params"]["xi"].values())


def test_greeks_match_finite_differences():
    sg = default()
    K = [0.85, 1.0, 1.1]
    args = dict(H=0.1, eta=1.9, rho=-0.9, xi=0.04, T=0.5, strikes=K, S0=1.0, r=0.03, kind="put")
    g = sg.greeks(**{k: v for k, v in args.items()})
    P = lambda **k: sg.price(**{**args, **k})["price"]
    h = 1e-4
    assert np.allclose(g["delta"], (P(S0=1 + h) - P(S0=1 - h)) / (2 * h), atol=2e-4)
    assert np.allclose(g["vega_xi"], (P(xi=0.04 + h) - P(xi=0.04 - h)) / (2 * h), rtol=1e-3, atol=1e-4)
    assert np.allclose(g["dP_drho"], (P(rho=-0.9 + h) - P(rho=-0.9 - h)) / (2 * h), atol=1e-4)
    assert np.allclose(g["theta"], -(P(T=0.5 + h) - P(T=0.5 - h)) / (2 * h), atol=1e-4)


def test_heston_otm_put_importance_sampling_is_unbiased():
    """Regression: the tilt search used to pick upward tilts for puts (zero apparent variance)."""
    QL = pytest.importorskip("QuantLib")
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
    from run import heston_ql
    from roughcv import Heston, price_heston
    kappa, theta, sigma, rho, v0, T, K = 1.34, 0.088, 0.76, -0.32, 0.075, 0.84, 0.665
    ref, T_ql = heston_ql(kappa, theta, sigma, rho, v0, T, K, "put")
    m = Heston(kappa=kappa, theta=theta, sigma=sigma, rho=rho, v0=v0, S0=1.0, T=T_ql, n_steps=100)
    r = price_heston(m, lambda s: np.maximum(K - s["S"][:, -1], 0.0), n_fit=10_000, n_test=10_000, seed=3)
    assert r.stderr > 0 and abs(r.price - ref) < 4 * r.stderr + 2e-4

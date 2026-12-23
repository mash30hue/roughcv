"""Regression tests for the 1.9 accuracy fixes."""
import numpy as np
import pytest

from roughcv import RoughBergomi
from roughcv.audit import mc_smile
from roughcv.calibrate import calibrate
from roughcv.surrogate import default


@pytest.mark.parametrize("H,T,n", [(0.05, 1.0, 50), (0.1, 0.5, 256), (0.3, 2.0, 64)])
def test_driver_variance_is_exact(H, T, n):
    """Var Y_t = t^(2H) at every grid point; the old weights lost up to 15% of it at H = 0.1."""
    var = (RoughBergomi(H=H, T=T, n_steps=n)._kernel_weights() ** 2).cumsum() * T / n
    np.testing.assert_allclose(var, (np.arange(1, n + 1) * T / n) ** (2 * H), rtol=1e-10)


def test_old_scheme_still_available_and_unknown_refused():
    old = RoughBergomi(H=0.1, T=0.5, scheme="riemann")._kernel_weights()
    assert (old ** 2).sum() * 0.5 / 256 < 0.9 * 0.5 ** 0.2
    with pytest.raises(ValueError):
        RoughBergomi(scheme="typo")._kernel_weights()


def test_otm_call_against_exact_simulation():
    """H = 0.1, eta = 1.9, rho = -0.9, xi = 0.04, T = 0.5, K = 1.1.  Exact joint Gaussian simulation (Cholesky)
    gives 12.7% (1,200 steps, 0.05 vol pts of noise); versions up to 1.8 gave 12.27%."""
    args = (0.1, 1.9, -0.9, 0.04, 0.5)
    assert abs(default().price(*args, [1.1])["iv"][0] - 0.127) < 0.0015
    iv, se = mc_smile(*args, [1.1], n_paths=40_000)
    assert abs(iv[0] - 0.127) < 0.0015 + 3 * se[0]


def _quotes(H, eta, rho, xi, noise, seed, T=(0.1, 0.25, 0.5, 1.0)):
    sg, rng, q = default(), np.random.default_rng(seed), []
    for t in T:
        K = np.exp(np.linspace(-2.0, 1.5, 10) * np.sqrt(xi * t))
        q += [{"T": t, "K": float(k), "iv": float(v), "spread": noise}
              for k, v in zip(K, sg.price(H, eta, rho, xi, t, K)["iv"] + noise * rng.standard_normal(len(K)))]
    return q


def test_h_not_pulled_to_band_boundary_and_interval_covers():
    """Parameter-dependent weights used to pull H to 0.12, where the error band changes size."""
    hs, inside = [], 0
    for seed in range(12):
        r = calibrate(_quotes(0.15, 1.5, -0.6, 0.05, 0.002, seed), xi_mode="flat")
        lo, hi = r["H_interval95"]
        hs.append(r["params"]["H"]); inside += lo <= 0.15 <= hi
    assert abs(np.median(hs) - 0.15) < 0.01 and inside >= 9
    assert sum(abs(h - 0.12) < 1e-3 for h in hs) <= 1


def test_interval_reported_when_h_is_sharply_identified():
    r = calibrate(_quotes(0.2, 1.8, -0.7, 0.05, 1e-4, 0), xi_mode="flat")
    lo, hi = r["H_interval95"]
    assert lo < 0.2 < hi and hi - lo < 0.05


def test_maturity_with_no_usable_quotes_is_dropped():
    q = _quotes(0.1, 1.9, -0.7, 0.04, 0.001, 1) + [{"T": 0.05, "K": 5.0, "iv": 0.2, "spread": 0.001}]
    r = calibrate(q, xi_mode="flat")
    assert len(r["maturities"]) == 4

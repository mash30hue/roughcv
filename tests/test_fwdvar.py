import numpy as np
import pytest

from roughcv.audit import mc_smile, mc_smile_curve
from roughcv.fwdvar import forward_variance_curve, varswap_total_variance, xi_on_grid

K = np.linspace(-1.0, 1.0, 11)


def test_flat_smile():
    assert abs(varswap_total_variance(K, np.full(11, 0.2), 1.0) - 0.04) < 1e-4
    with pytest.raises(ValueError):
        varswap_total_variance([-0.1, 0.1], [0.2, 0.2], 1.0)


def test_two_flat_smiles():
    c = forward_variance_curve([{"T": 1.0, "k": K, "iv": np.full(11, 0.3)},
                                {"T": 0.5, "k": K, "iv": np.full(11, 0.2)}])
    assert c["warnings"] == [] and np.allclose(c["xi"], [0.04, 0.14], atol=1e-3)
    assert np.allclose(xi_on_grid(c, [0, 0.49, 0.5, 2.0]), c["xi"][[0, 0, 1, 1]])


def test_calendar_arbitrage_clamped():
    c = forward_variance_curve([{"T": 0.5, "k": K, "iv": np.full(11, 0.3)},
                                {"T": 1.0, "k": K, "iv": np.full(11, 0.15)}])
    assert c["warnings"] and np.all(np.diff(c["w"]) >= 0)


def test_constant_curve_matches_flat():
    m = np.exp(np.linspace(-0.4, 0.4, 5))
    a = mc_smile(0.1, 1.5, -0.7, 0.04, 0.5, m, n_paths=4000, n_steps=64, seed=3)
    b = mc_smile_curve(0.1, 1.5, -0.7, lambda t: 0.04, 0.5, m, n_paths=4000, n_steps=64, seed=3)
    assert np.allclose(a[0], b[0], atol=1e-12) and np.allclose(a[1], b[1], atol=1e-12)


def test_step_curve_varswap_is_model_free():
    k = np.linspace(-1.5, 1.5, 41)
    c = {"T": np.array([0.5, 1.0]), "xi": np.array([0.02, 0.08])}
    iv, _ = mc_smile_curve(0.1, 1.5, -0.7, lambda t: xi_on_grid(c, t), 1.0, np.exp(k), n_paths=20000, n_steps=128)
    assert abs(varswap_total_variance(k, iv, 1.0) - 0.05) / 0.05 < 0.05


def test_exact_curve_calibration_removes_H_bias():
    from roughcv.calibrate_curve import calibrate_curve
    c = {"T": np.array([0.1, 0.3, 0.6, 1.0]), "xi": np.array([0.02, 0.035, 0.05, 0.06])}
    fn = lambda s: float(xi_on_grid(c, s))
    quotes = []
    for T in c["T"]:
        m = np.exp(np.linspace(-0.25, 0.15, 9) * np.sqrt(T / 0.3))
        iv, _ = mc_smile(0.12, 1.8, -0.75, fn, T, m, n_paths=40000, seed=7)
        quotes += [{"T": float(T), "K": float(K), "iv": float(v), "spread": 0.002} for K, v in zip(m, iv)]
    r = calibrate_curve(quotes, n_paths=8000, passes=2)
    assert abs(r["params"]["H"] - 0.12) < 0.01 and abs(r["params"]["rho"] + 0.75) < 0.02
    assert np.allclose(r["forward_variance_curve"]["xi"], c["xi"], rtol=0.03)

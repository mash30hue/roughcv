import numpy as np

from roughcv import RoughBergomi, price
from roughcv.signature import (expected_signature, flatten, path_signature,
                               segment_signature)


def test_chen_collinear_segments():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((5, 3))
    two = np.stack([0.3 * d, 0.7 * d], axis=1)
    np.testing.assert_allclose(flatten(path_signature(two, 4)), flatten(segment_signature(d, 4)), rtol=1e-10)


def test_level2_shuffle_identity():
    rng = np.random.default_rng(2)
    inc = rng.standard_normal((4, 10, 3))
    S1, S2 = path_signature(inc, 2)
    sym = S2.reshape(4, 3, 3) + S2.reshape(4, 3, 3).transpose(0, 2, 1)
    np.testing.assert_allclose(sym, S1[:, :, None] * S1[:, None, :], rtol=1e-10)


def test_expected_signature_matches_monte_carlo():
    rng = np.random.default_rng(3)
    n, N, paths = 8, 3, 400_000
    dW = rng.standard_normal((paths, n, 2)) * np.sqrt(1 / n)
    inc = np.concatenate([np.full((paths, n, 1), 1 / n), dW], axis=2)
    mc = flatten(path_signature(inc, N))
    se = mc.std(axis=0) / np.sqrt(paths)
    z = np.abs(mc.mean(axis=0) - expected_signature(1.0, n, 3, N)) / np.maximum(se, 1e-12)
    assert z.max() < 5.0


def test_rbergomi_martingale_and_variance():
    m = RoughBergomi(H=0.1, n_steps=32)
    sim = m.simulate(200_000, np.random.default_rng(4))
    assert abs(sim["S"][:, -1].mean() - 1.0) < 4 * sim["S"][:, -1].std() / np.sqrt(200_000)
    assert abs(sim["V"][:, -1].mean() / m.xi - 1.0) < 0.05


def test_control_variates_reduce_variance():
    m = RoughBergomi(H=0.1, n_steps=32)
    r1 = price(m, "log", features="signature", level=1, n_fit=20_000, n_test=20_000)
    r3 = price(m, "log", features="signature", level=3, n_fit=20_000, n_test=20_000)
    assert r3.variance_fraction < r1.variance_fraction < 1.0
    rc = price(m, "call", features="hybrid", level=3, n_fit=20_000, n_test=20_000)
    assert rc.variance_fraction < 0.2
    lo, hi = rc.ci95
    assert lo < rc.plain_price + 4 * rc.plain_stderr and hi > rc.plain_price - 4 * rc.plain_stderr


def test_generic_sde_ou_mean():
    from roughcv import SDE, estimate
    ou = SDE(drift=lambda t, x: -x, diffusion=lambda t, x: np.full((len(x), 1, 1), 0.5),
             x0=np.array([1.0]), n_steps=32)
    r = estimate(ou, lambda s: s["X"][:, -1, 0], level=2, n_fit=10_000, n_test=10_000)
    exact = (1 - 1 / 32) ** 32  # Euler mean
    assert abs(r.price - exact) < 4 * r.stderr + 1e-12
    # X_T is linear in the increments with weights ~ exp(-(T-t)); signatures
    # with time terms approximate those weights polynomially
    assert r.variance_fraction < 0.01


def test_volterra_fbm_variance():
    from roughcv import VolterraGaussian
    m = VolterraGaussian.riemann_liouville(0.3, n_steps=64)
    Y = m.simulate(100_000, np.random.default_rng(5))["X"][:, -1, 0]
    assert abs(Y.var() - 1.0) < 0.15  # Var = T^{2H} = 1 up to grid error


def test_heston_exact_moments_match_simulation():
    from roughcv import Heston, spectral_features
    m = Heston(n_steps=400)
    sim = m.simulate(100_000, np.random.default_rng(6))
    X, mu = spectral_features(sim, m, 3)
    z = (X.mean(0) - mu) / (X.std(0) / np.sqrt(len(X)))
    assert np.abs(z).max() < 4.0


def test_heston_spectral_cv_reduces_call_variance():
    from roughcv import Heston, spectral_features
    from roughcv.estimator import apply, fit_coefficients
    m, rng = Heston(n_steps=100), np.random.default_rng(7)
    s1, s2 = m.simulate(30_000, rng), m.simulate(30_000, rng)
    X1, mu = spectral_features(s1, m, 4)
    X2, _ = spectral_features(s2, m, 4)
    pay = lambda s: np.maximum(s["S"][:, -1] - 1.0, 0.0)
    r = apply(pay(s2), X2, mu, fit_coefficients(pay(s1), X1, mu))
    assert r.variance_fraction < 0.08


def test_adapted_features_exact_means():
    from roughcv.features import adapted_features
    m = RoughBergomi(H=0.1, n_steps=32)
    sim = m.simulate(100_000, np.random.default_rng(8))
    X, mu = adapted_features(sim, degree=4)
    z = (X.mean(0) - mu) / (X.std(0) / np.sqrt(len(X)))
    assert np.abs(z).max() < 4.5


def test_adapted_features_beat_signatures_on_log_payoff():
    m = RoughBergomi(H=0.1, n_steps=32)
    ra = price(m, "log", features="adapted", level=4, n_fit=20_000, n_test=20_000)
    rs = price(m, "log", features="signature", level=4, n_fit=20_000, n_test=20_000)
    assert ra.variance_fraction < 0.01 < rs.variance_fraction
    assert abs(ra.price - (-0.5 * m.xi * m.T)) < 4 * ra.stderr + 1e-6  # E log S_T = -xi T / 2


def test_heston_log_mgf_and_tilt_unbiased():
    from roughcv import Heston, log_mgf, price_heston
    m = Heston(n_steps=100)
    assert abs(log_mgf(m, 0.0)) < 1e-10 and abs(log_mgf(m, 1.0)) < 1e-8  # E[S_T] = S0 when r = 0
    pay = lambda s: np.maximum(s["S"][:, -1] - 1.3, 0.0)
    r_is = price_heston(m, pay, tilt="auto", n_fit=10_000, n_test=20_000, seed=1)
    r_pl = price_heston(m, pay, tilt=0, degree=0, n_fit=10_000, n_test=100_000, seed=2)
    assert r_is.tilt > 0 and r_is.stderr < 0.5 * r_pl.stderr * np.sqrt(5)  # beats plain per path
    assert abs(r_is.price - r_pl.price) < 4 * np.hypot(r_is.stderr, r_pl.stderr)


def test_neural_features_mean_zero_and_stopped():
    from roughcv import neural_hedge_features, nsd, nsd_width
    m = RoughBergomi(H=0.1, n_steps=32)
    sim = m.simulate(40_000, np.random.default_rng(9))
    tau = np.minimum((sim["S"] < 0.9).argmax(axis=1) + 32 * ~(sim["S"] < 0.9).any(axis=1), 32)
    for stop in (None, tau):
        X, mu = neural_hedge_features(sim, 32, stop_idx=stop)
        z = (X.mean(0) - mu) / (X.std(0) / np.sqrt(len(X)))
        assert np.abs(z).max() < 4.5
    assert abs(nsd(0.1) - 1 / 1.8) < 1e-12 and nsd_width(0.1) < nsd_width(0.45)

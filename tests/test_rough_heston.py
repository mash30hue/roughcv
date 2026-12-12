import numpy as np

from roughcv import RoughHeston, price


def test_rough_heston_mean_variance_matches_mc():
    m = RoughHeston()
    sim = m.simulate(50_000, np.random.default_rng(0))
    v_T = sim["V"][:, -1]
    se = v_T.std(ddof=1) / np.sqrt(len(v_T))
    exact = m.mean_variance(m.T)
    assert abs(v_T.mean() - exact) < 4.0 * se + 0.02 * exact


def test_rough_heston_price_martingale():
    m = RoughHeston()
    sim = m.simulate(50_000, np.random.default_rng(1))
    s_T = sim["S"][:, -1]
    se = s_T.std(ddof=1) / np.sqrt(len(s_T))
    assert abs(s_T.mean() - m.S0) < 4.0 * se


def test_rough_heston_classical_limit_H_half():
    m = RoughHeston(H=0.5, lam=1.5, theta=0.02, V0=0.04, T=1.0)
    exact = m.theta + (m.V0 - m.theta) * np.exp(-m.lam * m.T)
    assert abs(m.mean_variance(m.T) - exact) / exact < 0.01
    sim = m.simulate(50_000, np.random.default_rng(2), scheme="euler")
    v_T = sim["V"][:, -1]
    se = v_T.std(ddof=1) / np.sqrt(len(v_T))
    assert abs(v_T.mean() - exact) < 4.0 * se + 0.01 * exact


def test_rough_heston_hybrid_control_variates():
    r = price(RoughHeston(), "call", features="hybrid", level=3, n_fit=15_000, n_test=15_000, seed=3)
    assert r.variance_fraction < 0.30
    lo, hi = r.ci95
    assert lo < r.plain_price + 4.0 * r.plain_stderr and hi > r.plain_price - 4.0 * r.plain_stderr


def test_rough_heston_mean_reversion_off_equilibrium():
    # V0 != theta, so E[V_t] actually moves; checks the fractional Adams solver and the scheme.
    # nu small: the truncated Euler scheme goes negative often for larger nu (see README)
    m = RoughHeston(H=0.1, lam=1.0, theta=0.04, V0=0.01, nu=0.05, n_steps=128)
    sim = m.simulate(40_000, np.random.default_rng(4), scheme="euler")
    for i in (32, 128):
        v = sim["V"][:, i]
        se = v.std(ddof=1) / np.sqrt(len(v))
        exact = m.mean_variance(sim["t"][i])
        assert abs(v.mean() - exact) < 4.0 * se + 0.02 * exact
    assert abs(m.mean_variance(1.0, 1024) - m.mean_variance(1.0, 4096)) < 1e-4


def test_rough_heston_lift_kernel_l2_error():
    from scipy.special import gamma
    m = RoughHeston(H=0.1)
    c, x = m.lift_weights(n_factors=20)
    u = np.linspace(0.01, 1.0, 2_000)
    k_true = (u ** (m.H - 0.5)) / gamma(m.H + 0.5)
    k_approx = (c[:, None] * np.exp(-x[:, None] * u[None, :])).sum(axis=0)
    rel_l2 = np.sqrt(np.trapezoid((k_approx - k_true) ** 2, u) / np.trapezoid(k_true**2, u))
    assert rel_l2 < 0.05


def test_rough_heston_lift_removes_mean_bias():
    # nu = 0.2: the Euler scheme is ~5% low here (V < 0 on ~20% of steps); the lift is not.
    m = RoughHeston(H=0.1, lam=1.0, theta=0.04, nu=0.2, V0=0.01, T=1.0, n_steps=128)
    sim = m.simulate(40_000, np.random.default_rng(10), scheme="lift")
    assert (sim["V"] < 0.0).mean() == 0.0
    v_T = sim["V"][:, -1]
    se = v_T.std(ddof=1) / np.sqrt(len(v_T))
    exact = m.mean_variance(m.T)
    assert abs(v_T.mean() - exact) < 4.0 * se + 0.01 * exact

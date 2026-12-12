import numpy as np

from roughcv import HawkesProcess, estimate_hawkes, fit_hawkes, hawkes_features


def test_hawkes_poisson_limit():
    m = HawkesProcess(mu=[1.5, 2.5], alpha=np.zeros((2, 2)), beta=np.ones((2, 2)), T=4.0)
    paths = m.simulate(2_000, np.random.default_rng(10))
    counts = np.array([[np.sum(p["marks"] == 0), np.sum(p["marks"] == 1)] for p in paths], dtype=float)
    expected = m.mu * m.T
    se = np.sqrt(expected / len(paths))
    assert np.all(np.abs(counts.mean(axis=0) - expected) < 4.0 * se)


def test_hawkes_log_likelihood_poisson_exact():
    m = HawkesProcess(mu=[1.2, 0.8], alpha=np.zeros((2, 2)), beta=np.ones((2, 2)), T=5.0)
    p = m.simulate_one(np.random.default_rng(11))
    n0, n1 = np.sum(p["marks"] == 0), np.sum(p["marks"] == 1)
    exact = n0 * np.log(m.mu[0]) + n1 * np.log(m.mu[1]) - m.mu.sum() * m.T
    np.testing.assert_allclose(m.log_likelihood(p["times"], p["marks"]), exact, rtol=1e-12)


def test_hawkes_martingale_features_zero_mean():
    m = HawkesProcess(
        mu=[0.8, 0.6],
        alpha=[[0.6, 0.2], [0.2, 0.6]],
        beta=[[2.0, 2.0], [2.0, 2.0]],
        T=5.0,
    )
    paths = m.simulate(3_000, np.random.default_rng(12))
    X, mean = hawkes_features(m, paths, degree=1, include_intensity=True)
    np.testing.assert_allclose(mean, 0.0)
    se = X.std(axis=0, ddof=1) / np.sqrt(len(paths))
    z = np.abs(X.mean(axis=0) - mean) / np.maximum(se, 1e-12)
    assert z.max() < 4.5


def test_hawkes_mle_recovers_branching_ratio():
    true_m = HawkesProcess(mu=[1.0], alpha=[[0.8]], beta=[[2.0]], T=400.0)
    p = true_m.simulate_one(np.random.default_rng(13))
    fit = fit_hawkes(p["times"], p["marks"], T=true_m.T, dim=1)
    assert fit.success
    assert fit.log_likelihood >= true_m.log_likelihood(p["times"], p["marks"]) - 1e-6
    assert abs(fit.branching_ratio - true_m.branching_ratio) < 0.1


def test_hawkes_control_variates_reduce_variance():
    m = HawkesProcess(
        mu=[0.8, 0.8],
        alpha=[[0.8, 0.2], [0.2, 0.8]],
        beta=[[2.5, 2.5], [2.5, 2.5]],
        T=8.0,
    )
    ofi_call = lambda p: float(max(np.sum(p["marks"] == 0) - np.sum(p["marks"] == 1) - 2, 0))
    r = estimate_hawkes(m, ofi_call, n_fit=1_500, n_test=1_500, degree=1, include_intensity=True, seed=14)
    assert r.variance_fraction < 0.65
    lo, hi = r.ci95
    assert lo < r.plain_price + 4 * r.plain_stderr and hi > r.plain_price - 4 * r.plain_stderr


def test_hawkes_poly_features_zero_mean():
    m = HawkesProcess(mu=[0.8, 0.8], alpha=[[0.9, 0.3], [0.3, 0.9]], beta=[[2.5, 2.5], [2.5, 2.5]], T=10.0)
    paths = m.simulate(5_000, np.random.default_rng(20))
    X, mean = hawkes_features(m, paths, degree=1, include_intensity=True, poly_degree=2)
    np.testing.assert_allclose(mean, 0.0)
    se = X.std(axis=0, ddof=1) / np.sqrt(len(paths))
    z = np.abs(X.mean(axis=0) - mean) / np.maximum(se, 1e-12)
    assert z.max() < 4.0


def test_hawkes_ofi_sq_variance_reduction():
    m = HawkesProcess(mu=[0.8, 0.8], alpha=[[0.9, 0.3], [0.3, 0.9]], beta=[[2.5, 2.5], [2.5, 2.5]], T=10.0)
    ofi_sq = lambda p: float((np.sum(p["marks"] == 0) - np.sum(p["marks"] == 1)) ** 2)
    r = estimate_hawkes(m, ofi_sq, n_fit=2_000, n_test=2_000, degree=1, include_intensity=True,
                        poly_degree=2, seed=21)
    assert r.variance_fraction < 0.30
    lo, hi = r.ci95
    assert lo < r.plain_price + 4 * r.plain_stderr and hi > r.plain_price - 4 * r.plain_stderr


def test_int_sp_exp_matches_quadrature():
    from scipy.integrate import quad
    from roughcv.hawkes import _int_sp_exp
    beta = np.array([[2.5, 0.7], [1e-5, 4.0]])
    for t0, t1 in [(0.3, 1.1), (2.0, 2.0001)]:
        Ip = _int_sp_exp(t0, t1, beta, np.exp(-beta * (t1 - t0)), 3, [[1.0], [1, 1], [1, 2, 1], [1, 3, 3, 1]])
        for p in range(4):
            for idx in np.ndindex(beta.shape):
                ref = quad(lambda s: s**p * np.exp(-beta[idx] * (s - t0)), t0, t1, epsabs=1e-14)[0]
                assert abs(Ip[p][idx] - ref) < 1e-10 * max(1.0, abs(ref))


def test_hawkes_batch_features_match_per_path():
    from roughcv.hawkes import _path_martingale_features
    m = HawkesProcess(mu=[1.0, 0.7], alpha=[[0.3, 0.1], [0.2, 0.4]], beta=[[1.5, 2.0], [1.0, 3.0]], T=6.0)
    paths = m.simulate(200, np.random.default_rng(21))
    X, _ = hawkes_features(m, paths, degree=1, include_intensity=True, poly_degree=3)
    ref = np.vstack([_path_martingale_features(m, p, 1, True, 3) for p in paths])
    np.testing.assert_allclose(X, ref, rtol=1e-10, atol=1e-10)


def test_hawkes_batch_simulation_mean_count():
    # Total mean intensity M(t) = 2 + 0.2 y(t), y' = 2 - 0.8 y, y(0) = 0, so
    # E[N_T] = 2T + 0.5 (T - (1 - e^{-0.8 T}) / 0.8) exactly (= 24.375 at T = 10).
    m = HawkesProcess(mu=[1.0, 1.0], alpha=[[0.1, 0.1], [0.1, 0.1]], beta=[[1.0, 1.0], [1.0, 1.0]], T=10.0)
    a = np.array([len(p["times"]) for p in m.simulate(8000, np.random.default_rng(22))], float)
    exact = 2 * 10.0 + 0.5 * (10.0 - (1 - np.exp(-8.0)) / 0.8)
    assert abs(a.mean() - exact) < 4 * a.std() / np.sqrt(len(a))

from dataclasses import dataclass

import numpy as np

from roughcv import Heston, RoughHeston, price_american


@dataclass
class BlackScholes:
    S0: float = 1.0
    sigma: float = 0.2
    r: float = 0.06
    T: float = 1.0
    n_steps: int = 50

    def simulate(self, n_paths: int, rng: np.random.Generator) -> dict:
        dt = self.T / self.n_steps
        t = np.linspace(0.0, self.T, self.n_steps + 1)
        Z = rng.standard_normal((n_paths, self.n_steps))
        inc = (self.r - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * Z
        logS = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)
        return {"t": t, "dt": dt, "S": self.S0 * np.exp(logS)}


def crr_american_put(S0, K, sigma, r, T, steps=2000):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt)); d = 1.0 / u
    disc = np.exp(-r * dt); p = (np.exp(r * dt) - d) / (u - d)
    S = S0 * (u ** np.arange(steps, -1, -1)) * (d ** np.arange(0, steps + 1))
    V = np.maximum(K - S, 0.0)
    for _ in range(steps - 1, -1, -1):
        S = S[:-1] / u
        V = np.maximum(K - S, disc * (p * V[:-1] + (1.0 - p) * V[1:]))
    return float(V[0])


def test_bs_american_put_matches_binomial_tree():
    bs = BlackScholes()
    put = lambda S: np.maximum(1.0 - S, 0.0)
    res = price_american(bs, put, r=0.06, seed=0)
    tree = crr_american_put(1.0, 1.0, 0.2, 0.06, 1.0)
    assert abs(res.price - tree) < 0.003
    assert res.price >= res.european_price
    assert len(res.exercise_boundary) == 50


def test_american_neural_cv_reduces_variance_and_stays_consistent():
    bs = BlackScholes()
    put = lambda S: np.maximum(1.0 - S, 0.0)
    res = price_american(bs, put, r=0.06, seed=3, cv_width=64)
    assert res.stderr < 0.6 * res.plain_stderr
    assert abs(res.price - res.plain_price) < 4 * res.plain_stderr
    assert abs(res.price - crr_american_put(1.0, 1.0, 0.2, 0.06, 1.0)) < 0.003


def test_american_works_with_heston_and_rough_heston():
    put = lambda S: np.maximum(1.0 - S, 0.0)
    for model, seed in ((Heston(n_steps=64), 1), (RoughHeston(n_steps=64), 2)):
        res = price_american(model, put, n_fit=10_000, n_test=10_000, exercise_every=2, r=0.0, seed=seed)
        assert res.price >= res.european_price - 3.0 * res.stderr
        assert res.stderr > 0.0


def test_dual_upper_bound_brackets_european_at_zero_rate():
    # At r = 0 the Bermudan put equals the European put (Black-Scholes, exact GBM steps).
    import numpy as np
    from scipy.stats import norm
    from roughcv import price_american
    from roughcv.american_dual import dual_upper_bound

    class BS:
        S0, sigma, r, T, n_steps = 1.0, 0.2, 0.0, 1.0, 20
        def simulate(self, n, rng):
            dt = self.T / self.n_steps
            z = rng.standard_normal((n, self.n_steps))
            logS = np.concatenate([np.zeros((n, 1)), np.cumsum(-0.5 * self.sigma**2 * dt + self.sigma * np.sqrt(dt) * z, 1)], 1)
            return {"t": np.linspace(0, self.T, self.n_steps + 1), "S": self.S0 * np.exp(logS)}

    m = BS()
    pay = lambda S: np.maximum(1.0 - S, 0.0)
    res = price_american(m, pay, n_fit=10_000, n_test=10_000, r=0.0)
    d = dual_upper_bound(m, pay, res.policy, n_outer=400, n_inner=80, lower=res.price, lower_stderr=res.stderr)
    exact = 2 * norm.cdf(0.1) - 1  # ATM put, sigma = 0.2, T = 1, r = 0
    assert res.price - 4 * res.stderr < exact < d.upper + 4 * d.upper_stderr
    assert d.upper - res.price < 0.003

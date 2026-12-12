"""Reference pricer checks (from Gemini's G8 tests, reviewed)."""
import numpy as np
import pytest

from roughcv import price_american
from roughcv.american_dual import dual_upper_bound
from roughcv.reference import american_bs, bermudan_bs, european_bs


def test_american_call_no_dividend_is_european():
    assert american_bs(1.15, 1.0, 0.04, 0.3, 0.75, "call") == pytest.approx(european_bs(1.15, 1.0, 0.04, 0.3, 0.75, "call"), abs=1e-4)  # CRR odd-even oscillation


def test_american_put_literature_value():
    assert american_bs(1.0, 1.0, 0.05, 0.2, 1.0) == pytest.approx(0.06090, abs=5e-5)


def test_bermudan_put_zero_rate_is_european():
    assert bermudan_bs(1.0, 1.0, 0.0, 0.2, 1.0, 12) == pytest.approx(european_bs(1.0, 1.0, 0.0, 0.2, 1.0), abs=1e-6)


def test_bermudan_between_european_and_american():
    e, a = european_bs(1, 1, 0.05, 0.2, 1), american_bs(1, 1, 0.05, 0.2, 1)
    b50, b250 = bermudan_bs(1, 1, 0.05, 0.2, 1, 50), bermudan_bs(1, 1, 0.05, 0.2, 1, 250)
    assert e < b50 < b250 < a + 1e-5 and a - b250 < 5e-5
    assert bermudan_bs(1, 1, 0.05, 0.2, 1, 1) == pytest.approx(e, abs=1e-6)


def test_lsmc_and_dual_bracket_exact_bermudan():
    class BS:
        S0, sigma, r, T, n_steps = 1.0, 0.2, 0.05, 1.0, 20
        def simulate(self, n, rng):
            dt = self.T / self.n_steps
            z = rng.standard_normal((n, self.n_steps))
            inc = (self.r - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * z
            return {"t": np.linspace(0, self.T, self.n_steps + 1),
                    "S": np.exp(np.concatenate([np.zeros((n, 1)), np.cumsum(inc, 1)], 1))}
    m, pay = BS(), (lambda S: np.maximum(1.0 - S, 0.0))
    res = price_american(m, pay, n_fit=20_000, n_test=20_000, r=0.05, cv_width=32)
    d = dual_upper_bound(m, pay, res.policy, n_outer=400, n_inner=80, lower=res.price, lower_stderr=res.stderr)
    exact = bermudan_bs(1, 1, 0.05, 0.2, 1, 20)
    assert res.price - 4 * res.stderr < exact < d.upper + 4 * d.upper_stderr

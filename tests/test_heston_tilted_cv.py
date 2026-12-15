import numpy as np

from roughcv.classic import heston_call
from roughcv.heston import Heston, price_heston


def test_tilted_control_variates_unbiased_and_better():
    """Degree-4 CVs with exact Q-moments under a strong tilt: unbiased and lower variance than IS alone."""
    m = Heston(kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7, v0=0.04, T=1.0, n_steps=100)
    pay = lambda sim: np.maximum(sim["S"][:, -1] - 1.3, 0.0)
    ex = heston_call(1.0, 1.3, 1.0, 1.5, 0.04, 0.5, -0.7, 0.04)[0]
    a = price_heston(m, pay, tilt=4.0, degree=0, n_fit=8000, n_test=8000, seed=3)
    b = price_heston(m, pay, tilt=4.0, degree=4, n_fit=8000, n_test=8000, seed=3)
    assert abs(b.price - ex) < 4 * b.stderr + 2e-5      # 2e-5: Euler bias at 100 steps
    assert b.stderr < 0.8 * a.stderr

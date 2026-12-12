"""The shipped surrogate agrees with roughcv's own Monte Carlo inside its error bars."""
import numpy as np

from roughcv.surrogate import default


def test_surrogate_matches_monte_carlo_atm():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from surrogate.gen_data import label
    import surrogate.gen_data as g
    sg = default()
    theta = (0.15, 1.5, -0.7, 0.05, 1.0)
    iv, se, T, zz = label(theta, n_paths=20_000, seed=123, grid="random")

    j = int(np.nanargmax(T))
    X = np.column_stack([np.tile(theta[:4], (13, 1)), np.full(13, T[j]), zz[j]])
    m, s = sg.predict_rows(X)
    hw = sg.half_width(X, s, 99)
    assert np.all(np.abs(m - iv[j]) <= hw + 4 * se[j])


def test_domain_refusal():
    sg = default()
    import pytest
    with pytest.raises(ValueError):
        sg.price(0.1, 1.9, -0.9, 0.04, 3.0, [1.0])

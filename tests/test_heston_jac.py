import numpy as np
import pytest

from roughcv.classic import heston_iv, heston_iv_jac


@pytest.mark.parametrize("T", [0.1, 1.0])
def test_heston_iv_jac_matches_central_fd(T):
    F, K = 100.0, 100.0 * np.exp(np.linspace(-0.3, 0.2, 9))
    # the quadrature range depends on max(v0, theta); keep the bumped parameter off that max so the finite
    # difference does not also move the nodes
    for p, cols in (([2.0, 0.04, 0.6, -0.7, 0.05], [0, 1, 2, 3]), ([2.0, 0.06, 0.6, -0.7, 0.04], [4])):
        iv, J = heston_iv_jac(F, K, T, *p)
        for j in cols:
            h = 1e-5 * abs(p[j])
            up, dn = list(p), list(p)
            up[j] += h
            dn[j] -= h
            fd = (heston_iv(F, K, T, *up) - heston_iv(F, K, T, *dn)) / (2 * h)
            # far wings at short maturity: OTM price ~1e-6 of F, so the price itself is cancellation-limited
            m = (np.abs(fd) > 1e-6) & (np.abs(np.log(K / F)) <= 2.5 * 0.2 * np.sqrt(T))
            assert np.all(np.abs(J[m, j] - fd[m]) < 1e-4 * np.abs(fd[m]) + 1e-6), j

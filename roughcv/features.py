"""Control-variate feature families with known means.

* ``signature``: level-1..N signature of the time-augmented path (t, W^1, W^2)
  (Paper 05). Exact means from :func:`roughcv.signature.expected_signature`.
* ``hedge``: discrete hedge integrals sum_i tau_i^p Delta_i (S_{i+1} - S_i) with
  Black-Scholes delta at spot variance. S is a martingale on the grid and the
  integrands are adapted, so every feature has mean exactly zero.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .signature import expected_signature, flatten, path_signature

_SIG_MEAN_CACHE: dict = {}


def signature_features(sim: dict, level: int, channels=(1, 2)) -> tuple[np.ndarray, np.ndarray]:
    dW, dt = sim["dW"], sim["dt"]
    n_paths, n, _ = dW.shape
    inc = np.concatenate([np.full((n_paths, n, 1), dt), dW[:, :, [c - 1 for c in channels]]], axis=2)
    X = flatten(path_signature(inc, level))
    key = (n * dt, n, inc.shape[2], level)
    if key not in _SIG_MEAN_CACHE:
        _SIG_MEAN_CACHE[key] = expected_signature(n * dt, n, inc.shape[2], level)
    return X, _SIG_MEAN_CACHE[key]


def hedge_features(sim: dict, strike: float, degree: int = 2) -> tuple[np.ndarray, np.ndarray]:
    S, V, t = sim["S"], sim["V"], sim["t"]
    tau = t[-1] - t[:-1]
    s = np.sqrt(np.maximum(V[:, :-1] * tau, 1e-300))
    d1 = (np.log(S[:, :-1] / strike) + 0.5 * s**2) / s
    delta = norm.cdf(d1)
    dS = np.diff(S, axis=1)
    X = np.stack([(delta * tau**p * dS).sum(axis=1) for p in range(degree + 1)], axis=1)
    return X, np.zeros(X.shape[1])


def _gaussian_moment(var: np.ndarray, q: int) -> np.ndarray:
    """E[Z^q] for Z ~ N(0, var): (q-1)!! var^(q/2) for even q, 0 for odd q."""
    if q % 2:
        return np.zeros_like(var)
    df = 1.0
    for j in range(q - 1, 0, -2):
        df *= j
    return df * var ** (q // 2)


def adapted_features(sim: dict, degree: int = 5, clock: str = "model") -> tuple[np.ndarray, np.ndarray]:
    """Model-adapted features of Paper 05 (Theorem C) for a Gaussian Volterra state Y:

        int_0^T theta(t)^p Y_t^q dX^c_t,  c in {dt, dW^1, dW^2},  p + q <= degree,

    as left-point (Ito) sums on the simulation grid. The dW-integrals have mean exactly zero;
    the dt-integrals have mean sum_i theta(t_i)^p E[Y_i^q] dt, exact because Y_i is Gaussian
    with the scheme's own variance ``varY``. ``clock`` is "model" (theta = t^(2H)) or
    "calendar" (theta = t). There are 3 * C(degree+2, 2) - (degree + 1) features
    (the deterministic q = 0 dt-integrals are constants and are left out).
    """
    t, dt, dW, Y, varY = sim["t"][:-1], sim["dt"], sim["dW"], sim["Y"][:, :-1], sim["varY"][:-1]
    th = t ** (2 * sim["H"]) if clock == "model" else t
    cols, means = [], []
    for total in range(degree + 1):
        for q in range(total + 1):
            p = total - q
            g = th**p * Y**q  # (paths, n), adapted: uses left-point values
            if q > 0:  # q = 0 dt-integrals are deterministic constants: skip them
                cols.append(g.sum(axis=1) * dt)
                means.append(float((th**p * _gaussian_moment(varY, q)).sum() * dt))
            for c in range(dW.shape[2]):
                cols.append((g * dW[:, :, c]).sum(axis=1))
                means.append(0.0)
    return np.stack(cols, axis=1), np.array(means)

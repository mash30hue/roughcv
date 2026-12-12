"""Truncated path signatures by Chen's relation, and their exact means
for piecewise-linear interpolations of time-augmented Brownian motion.

A truncated signature is a list ``[S_1, ..., S_N]`` where ``S_k`` has shape
``(batch, d**k)``. Words are flattened with the first letter most significant.
"""
from __future__ import annotations

from math import factorial

import numpy as np


def n_features(d: int, N: int) -> int:
    """Number of signature coordinates of levels 1..N in dimension d."""
    return sum(d**k for k in range(1, N + 1))


def segment_signature(delta: np.ndarray, N: int) -> list[np.ndarray]:
    """Signature of a linear segment with increment ``delta`` (batch, d):
    level k is delta^{(x)k} / k!."""
    b, d = delta.shape
    levels = [delta.copy()]
    for k in range(2, N + 1):
        nxt = (levels[-1][:, :, None] * delta[:, None, :]).reshape(b, d**k) / k
        levels.append(nxt)
    return levels


def chen(A: list[np.ndarray], B: list[np.ndarray], N: int) -> list[np.ndarray]:
    """Chen product of two truncated signatures (level 0 equal to 1)."""
    out = []
    for k in range(1, N + 1):
        C = A[k - 1] + B[k - 1]
        for i in range(1, k):
            a, c = A[i - 1], B[k - i - 1]
            C = C + (a[..., :, None] * c[..., None, :]).reshape(*a.shape[:-1], -1)
        out.append(C)
    return out


def path_signature(increments: np.ndarray, N: int) -> list[np.ndarray]:
    """Signature of piecewise-linear paths given increments (batch, n, d)."""
    sig = segment_signature(increments[:, 0, :], N)
    for j in range(1, increments.shape[1]):
        sig = chen(sig, segment_signature(increments[:, j, :], N), N)
    return sig


def flatten(sig: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(sig, axis=-1)


def _double_factorial_odd(m: int) -> float:
    """(m-1)!! for even m (Gaussian moment E g^m), 0 for odd m."""
    if m % 2:
        return 0.0
    out = 1.0
    for j in range(m - 1, 0, -2):
        out *= j
    return out


def expected_segment_signature(h: float, d: int, N: int, n_time: int = 1) -> list[np.ndarray]:
    """E[signature of one linear segment] when the first ``n_time`` coordinates
    move deterministically by h and the rest are independent N(0, h)."""
    out = []
    for k in range(1, N + 1):
        words = np.array(np.unravel_index(np.arange(d**k), (d,) * k)).T  # (d^k, k)
        vals = np.empty(d**k)
        for w_idx, w in enumerate(words):
            counts = np.bincount(w, minlength=d)
            v = h ** counts[:n_time].sum()
            for j in range(n_time, d):
                v *= _double_factorial_odd(int(counts[j])) * h ** (counts[j] / 2)
            vals[w_idx] = v
        out.append(vals[None, :] / factorial(k))
    return out


def expected_signature(T: float, n_steps: int, d: int, N: int, n_time: int = 1) -> np.ndarray:
    """Exact mean of the level-1..N signature of the piecewise-linear
    interpolation, on a uniform grid of ``n_steps``, of (t, W^1, ..., W^{d-1})."""
    seg = expected_segment_signature(T / n_steps, d, N, n_time)
    sig = seg
    for _ in range(n_steps - 1):
        sig = chen(sig, seg, N)
    return flatten(sig)[0]

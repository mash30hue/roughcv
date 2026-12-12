"""Deterministic Black-Scholes reference prices (European, Bermudan, American), used to check
the Monte Carlo lower/upper bounds. Drafted with Gemini (task G8), reviewed: the Bermudan
backward step now discounts only the continuation value (the draft discounted the exercise
value too), and the degenerate sigma = 0 branch was dropped."""
from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.stats import norm


def _check(S0, K, sigma, T, kind):
    if S0 <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        raise ValueError("need S0, K, sigma, T > 0")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def _payoff(S, K, kind):
    return np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)


def european_bs(S0, K, r, sigma, T, kind="put", q=0.0) -> float:
    _check(S0, K, sigma, T, kind)
    v = sigma * np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    if kind == "call":
        return float(S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1))


def _crr(S0, K, r, sigma, T, kind, q, n):
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt)); d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(n + 1)
    V = _payoff(S0 * u**j * d ** (n - j), K, kind)
    for step in range(n - 1, -1, -1):
        j = np.arange(step + 1)
        V = np.maximum(disc * (p * V[1:step + 2] + (1 - p) * V[:step + 1]), _payoff(S0 * u**j * d ** (step - j), K, kind))
    return float(V[0])


def american_bs(S0, K, r, sigma, T, kind="put", q=0.0, n_steps=2000) -> float:
    """CRR tree with Richardson extrapolation over n_steps and n_steps // 2."""
    _check(S0, K, sigma, T, kind)
    n = max(int(n_steps), 4)
    return 2.0 * _crr(S0, K, r, sigma, T, kind, q, n) - _crr(S0, K, r, sigma, T, kind, q, n // 2)


def bermudan_bs(S0, K, r, sigma, T, n_exercise, kind="put", q=0.0, grid_points=8192, std_devs=10.0) -> float:
    """Exercise only at t_k = k T / n_exercise, k = 1..n_exercise. Backward induction on a uniform
    log-price grid; the exact Gaussian transition between dates is applied by FFT correlation."""
    _check(S0, K, sigma, T, kind)
    dt = T / n_exercise
    m, s = (r - q - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt)
    x0 = np.log(S0)
    half = std_devs * sigma * np.sqrt(T) + abs(r - q - 0.5 * sigma**2) * T
    n = int(grid_points)
    x = np.linspace(x0 - half, x0 + half, n)
    dx = x[1] - x[0]
    L = next_fast_len(2 * n - 1)
    # h[(j - i) mod L] = P(X_{t+dt} in cell j | X_t = x_i), lag d = j - i
    lag = np.concatenate([np.arange(0, n), np.zeros(L - 2 * n + 1), np.arange(-(n - 1), 0)]) * dx
    h = norm.pdf(lag, loc=m, scale=s) * dx
    h[n:L - (n - 1)] = 0.0
    H = np.conj(fft(h))

    def expect(V):
        return np.real(ifft(fft(V, n=L) * H)[:n])

    Z = _payoff(np.exp(x), K, kind)
    disc = np.exp(-r * dt)
    V = Z.copy()
    for _ in range(n_exercise - 1):
        V = np.maximum(Z, disc * expect(V))
    V0 = disc * expect(V)
    return float(np.interp(x0, x, V0))

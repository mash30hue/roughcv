"""Semi-closed-form rough Heston European option prices (El Euch and Rosenbaum 2019).

Drafted by Gemini Pro from a spec (task G15); reviewed by Claude: Riccati coefficients
for this package's convention (nu multiplies sqrt(V) directly), Diethelm-Ford-Freed
predictor/corrector weights, product-trapezoidal fractional-integral weights and the
Lewis (2001) formula checked; tested against classical Heston at H = 1/2 and against
roughcv's Monte Carlo engine at small H (tests/test_rough_heston_cf.py).

Model (same as roughcv.RoughHeston):
    V_t = V0 + int K(t-s) lam (theta - V_s) ds + int K(t-s) nu sqrt(V_s) dW_s,
    K(u) = u^(H-1/2) / Gamma(H+1/2),  dS = S sqrt(V) (rho dW + sqrt(1-rho^2) dW_perp), zero rates.
Characteristic function of X_T = log(S_T / S0):
    phi(u) = exp(lam theta I^1 h(T) + V0 I^(1-alpha) h(T)),  alpha = H + 1/2,
    D^alpha h = -(u^2 + i u)/2 + (i u rho nu - lam) h + nu^2 h^2 / 2,  h(0) = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gamma, ndtr


def rough_heston_cf(u, H, lam, theta, nu, rho, V0, T, n_steps=200):
    """E[exp(i u log(S_T/S0))] for an array of complex u, via the fractional Adams scheme."""
    u = np.atleast_1d(np.asarray(u, dtype=np.complex128))
    alpha = H + 0.5
    dt = T / n_steps
    c0 = -0.5 * (u * u + 1j * u)
    c1 = 1j * u * rho * nu - lam
    c2 = 0.5 * nu * nu
    # predictor (product rectangle) weights b_k, corrector (product trapezoid) weights
    k = np.arange(n_steps, dtype=np.float64)
    b = (dt ** alpha / gamma(alpha + 1.0)) * ((k + 1.0) ** alpha - k ** alpha)
    n = np.arange(1, n_steps + 1, dtype=np.float64)
    a0 = (n - 1.0) ** (alpha + 1.0) - (n - 1.0 - alpha) * n ** alpha
    m = np.arange(1, n_steps, dtype=np.float64)
    w = np.empty(n_steps)
    w[0] = 0.0
    w[1:] = (m + 1.0) ** (alpha + 1.0) + (m - 1.0) ** (alpha + 1.0) - 2.0 * m ** (alpha + 1.0)
    c_a = dt ** alpha / gamma(alpha + 2.0)
    # Semi-implicit corrector (Gemini G17): the product-trapezoid step
    #   h = c_a (a0 F0 + conv + c0 + c1 h + c2 h^2)
    # is solved exactly as a quadratic A h^2 - B h + rhs = 0 (A = c_a c2, B = 1 - c_a c1), taking the
    # root continuous with h_j (the small root 2 rhs / (B + D), sign of D aligned with B to avoid
    # cancellation). Unlike the explicit predictor this stays finite at large |u| for small H.
    A = c_a * c2
    B = 1.0 - c_a * c1
    h = np.zeros((n_steps + 1, u.size), dtype=np.complex128)
    F = np.zeros_like(h)
    F[0] = c0
    for j in range(n_steps):
        conv = w[j:0:-1] @ F[1: j + 1] if j > 0 else 0.0
        rhs = c_a * (a0[j] * F[0] + conv + c0)
        D = np.sqrt(B * B - 4.0 * A * rhs)
        D = np.where(np.real(np.conj(B) * D) < 0.0, -D, D)
        r1 = 2.0 * rhs / (B + D)
        r2 = (B + D) / (2.0 * A)
        hj = np.where(np.abs(r1 - h[j]) <= np.abs(r2 - h[j]), r1, r2)
        h[j + 1] = hj
        F[j + 1] = c0 + c1 * hj + c2 * hj * hj
    I1 = dt * (0.5 * h[0] + h[1:-1].sum(axis=0) + 0.5 * h[-1])           # I^1 h(T), trapezoid
    beta = 1.0 - alpha                                                     # I^(1-alpha) h(T)
    if beta <= 1e-12:
        Ib = h[-1]
    else:
        N = float(n_steps)
        nmj = N - np.arange(1, n_steps, dtype=np.float64)
        wb = np.empty(n_steps + 1)
        wb[0] = (N - 1.0) ** (beta + 1.0) - (N - 1.0 - beta) * N ** beta
        wb[1:-1] = (nmj + 1.0) ** (beta + 1.0) + (nmj - 1.0) ** (beta + 1.0) - 2.0 * nmj ** (beta + 1.0)
        wb[-1] = 1.0
        Ib = (dt ** beta / gamma(beta + 2.0)) * (wb @ h)
    return np.exp(lam * theta * I1 + V0 * Ib)


def rough_heston_prices(strikes, H, lam, theta, nu, rho, V0, T, S0=1.0, kind="call", n_steps=200, n_u=160):
    """European prices by the Lewis (2001) formula with Gauss-Legendre quadrature, all strikes at once:
    C = S0 - sqrt(S0 K)/pi int_0^inf Re[e^{i u k} phi(u - i/2)] / (u^2 + 1/4) du,  k = log(S0/K).

    The frequency cutoff is 20 / sqrt(variance scale): the rough Heston characteristic function decays
    more slowly than a Gaussian, and a cutoff of 8 left ~0.01 vol pt errors (checked up to 24).
    The explicit Adams scheme is stiff at large frequencies for small H, so if the characteristic
    function comes back non-finite the time grid is refined (up to 16x) before giving up."""
    K = np.atleast_1d(np.asarray(strikes, dtype=np.float64))
    s_eff = np.sqrt(max(V0, theta, 1e-4) * T)
    u_max = float(np.clip(20.0 / s_eff, 20.0, 400.0))
    x, wx = np.polynomial.legendre.leggauss(n_u)
    u = 0.5 * u_max * (x + 1.0)
    w = 0.5 * u_max * wx
    n = n_steps
    with np.errstate(all="ignore"):
        while True:
            phi = rough_heston_cf(u - 0.5j, H, lam, theta, nu, rho, V0, T, n_steps=n)
            if np.all(np.isfinite(phi)):
                break
            if n >= 16 * n_steps:
                raise FloatingPointError("rough Heston characteristic function did not converge (stiff parameters)")
            n *= 2
    k = np.log(S0 / K)[:, None]
    integrand = np.real(np.exp(1j * k * u[None, :]) * phi[None, :]) / (u[None, :] ** 2 + 0.25)
    calls = S0 - (np.sqrt(S0 * K) / np.pi) * (integrand @ w)
    if kind == "call":
        return calls
    if kind == "put":
        return calls - S0 + K
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def implied_vol(prices, strikes, T, S0=1.0, kind="call"):
    """Black-Scholes implied vol (zero rates), vectorised bisection; NaN outside no-arbitrage bounds."""
    P, K = np.broadcast_arrays(np.asarray(prices, dtype=np.float64), np.asarray(strikes, dtype=np.float64))
    if kind == "call":
        lb, ub = np.maximum(S0 - K, 0.0), np.full_like(K, S0)
    else:
        lb, ub = np.maximum(K - S0, 0.0), K
    valid = (P > lb) & (P < ub)
    lo, hi = np.full_like(P, 1e-6), np.full_like(P, 5.0)
    lm, sq = np.log(S0 / K), np.sqrt(T)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = mid * sq
        d1 = (lm + 0.5 * s * s) / s
        d2 = d1 - s
        bs = S0 * ndtr(d1) - K * ndtr(d2) if kind == "call" else K * ndtr(-d2) - S0 * ndtr(-d1)
        lo, hi = np.where(bs < P, mid, lo), np.where(bs >= P, mid, hi)
    return np.where(valid, 0.5 * (lo + hi), np.nan)


def _heston_cf_closed(u, lam, theta, nu, rho, V0, T):
    """Classical Heston CF (little Heston trap); dV = lam (theta - V) dt + nu sqrt(V) dW."""
    u = np.asarray(u, dtype=np.complex128)
    beta = lam - 1j * u * rho * nu
    d = np.sqrt(beta * beta + nu * nu * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = (lam * theta / (nu * nu)) * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = ((beta - d) / (nu * nu)) * ((1.0 - e) / (1.0 - g * e))
    return np.exp(C + V0 * D)

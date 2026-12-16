"""Rough fractional stochastic volatility (RFSV) estimation and forecasting from daily OHLC data.

Gatheral, Jaisson and Rosenbaum (2018): log sigma_t behaves like nu * fBM(H).  Then
    E[log sigma_{t+D} | F_t] = cos(H pi)/pi * D^(H+1/2) * int_0^inf log sigma_{t-s} / ((s+D) s^(H+1/2)) ds
    E[sigma^2_{t+D} | F_t]  ~ exp(2 E[log sigma_{t+D}|F_t] + 2 c nu^2 D^(2H)),
    c = Gamma(3/2-H) / (Gamma(H+1/2) Gamma(2-2H)).
Daily variance proxy: Garman-Klass from open/high/low/close (much less noisy than close-to-close).
"""
from __future__ import annotations

import math

import numpy as np


def garman_klass(o, h, l, c):
    """Daily Garman-Klass variance estimate (per day, not annualised)."""
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    hl, co = np.log(h / l), np.log(c / o)
    v = 0.5 * hl ** 2 - (2 * math.log(2) - 1) * co ** 2
    return np.maximum(v, 1e-10)


def estimate_rfsv(log_sigma, lags=(1, 2, 3, 4, 5, 7, 10, 14, 20)):
    """H and nu from the variogram m(D) = mean |log s_{t+D} - log s_t|^2 ~ nu^2 D^(2H) (lags in days)."""
    x = np.asarray(log_sigma, dtype=float)
    lags = np.asarray(lags)
    m = np.array([np.mean((x[k:] - x[:-k]) ** 2) for k in lags])
    slope, icpt = np.polyfit(np.log(lags), np.log(m), 1)
    H = float(np.clip(slope / 2, 0.01, 0.49))
    nu = float(math.exp(icpt / 2))
    return H, nu


def _weights(H, D, n):
    """Discretised predictor weights on past days s = 1..n (log sigma_{t-s+1}), normalised to sum 1."""
    s = np.arange(n) + 0.5
    w = 1.0 / ((s + D) * s ** (H + 0.5))
    return w / w.sum()


def rfsv_forecast_variance(log_sigma_hist, H, nu, horizon=21, n_hist=500):
    """Forecast of the average daily variance over the next `horizon` days (per day units)."""
    x = np.asarray(log_sigma_hist, dtype=float)[-n_hist:][::-1]   # most recent first
    c = math.gamma(1.5 - H) / (math.gamma(H + 0.5) * math.gamma(2 - 2 * H))
    out = 0.0
    for D in range(1, horizon + 1):
        m = float(_weights(H, D, len(x)) @ x)
        out += math.exp(2 * m + 2 * c * nu ** 2 * D ** (2 * H))
    return out / horizon

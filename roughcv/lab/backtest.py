"""Variance-swap backtester with honest accounting.

Each trade is a 1-month (21 trading day) variance swap on the index, entered at the close, struck at the
VIX level (squared, in vol points; the VIX is a 30-day variance-swap rate), and settled on realised
close-to-close variance over the next 21 days (annualised x 252).  P&L is in vega-notional units:
    pnl = position * (K^2 - RV^2) / (2 K),   K and RV in vol points,
so a pnl of 1 means one vol point on 1 unit of vega notional.  Trades do not overlap (one every 21 days),
so the statistics are not inflated by overlapping windows.  Costs: `cost_vol` vol points off the strike
on every trade (paid whichever way you trade).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def varswap_backtest(df, signal, horizon=21, cost_vol=0.5):
    """df: DataFrame indexed by date with columns close and vix. signal: Series in [-1, 1] (+1 = short var,
    i.e. sell volatility; -1 = buy). Returns a DataFrame of trades."""
    close, vix = df["close"].to_numpy(float), df["vix"].to_numpy(float)
    sig = signal.reindex(df.index).to_numpy(float)
    r = np.diff(np.log(close))
    rows = []
    i = 0
    while i + horizon < len(df):
        pos = sig[i]
        if np.isfinite(pos) and np.isfinite(vix[i]):
            K = vix[i]
            rv = math.sqrt(252.0 / horizon * np.sum(r[i:i + horizon] ** 2)) * 100
            Keff = K - cost_vol * np.sign(pos) if pos != 0 else K
            pnl = pos * (Keff ** 2 - rv ** 2) / (2 * K)
            rows.append((df.index[i], df.index[i + horizon], pos, K, rv, pnl))
        i += horizon
    return pd.DataFrame(rows, columns=["entry", "exit", "position", "strike_vol", "realised_vol", "pnl"])


def summary(trades, per_year=12):
    """Sharpe (annualised from monthly trades), hit rate, worst trade, max drawdown, mean P&L."""
    p = trades["pnl"].to_numpy(float)
    active = trades["position"].to_numpy(float) != 0
    eq = np.cumsum(p)
    dd = float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0
    sd = p.std(ddof=1) if len(p) > 1 else float("nan")
    return {"trades": int(len(p)), "active": int(active.sum()), "mean_pnl": float(p.mean()),
            "sharpe": float(p.mean() / sd * math.sqrt(per_year)) if sd > 0 else float("nan"),
            "hit_rate": float((p[active] > 0).mean()) if active.any() else float("nan"),
            "worst": float(p.min()), "max_drawdown": dd, "total": float(eq[-1]) if len(eq) else 0.0}

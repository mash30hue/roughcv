"""Backtest: sell 1-month S&P 500 variance only when the rough-vol forecast says implied is rich.

Usage: python lab/run_varswap.py DATA_DIR  (DATA_DIR holds GSPC.csv, VIX.csv, VIX3M.csv from Yahoo Finance).
All parameters (H, nu, scale) are re-estimated each month from the past 500 days only: no look-ahead.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from roughcv.lab import estimate_rfsv, garman_klass, rfsv_forecast_variance, summary, varswap_backtest  # noqa: E402


def rd(d, name):
    return pd.read_csv(f"{d}/{name}.csv", skiprows=[1, 2], index_col=0, parse_dates=True)


def load(d, price="GSPC", vol="VIX", vol3m="VIX3M"):
    """Daily OHLC of `price` with its implied-vol index `vol` in column vix (the variance-swap strike)."""
    g = rd(d, price)
    df = pd.DataFrame({"open": g["Open"], "high": g["High"], "low": g["Low"], "close": g["Close"]})
    df["vix"] = rd(d, vol)["Close"]
    try:
        df["vix3m"] = rd(d, vol3m)["Close"] if vol3m else np.nan
    except FileNotFoundError:
        df["vix3m"] = np.nan
    df = df.dropna(subset=["close", "vix"])
    df = df[(df["high"] > df["low"]) & (df["open"] > 0)]   # early years have no intraday range
    return df


def forecasts(df, horizon=21, window=500):
    gk = garman_klass(df["open"], df["high"], df["low"], df["close"])
    ls = 0.5 * np.log(gk)
    r2 = np.r_[np.nan, np.diff(np.log(df["close"].to_numpy())) ** 2]
    rough, naive, Hs, nus = (np.full(len(df), np.nan) for _ in range(4))
    for i in range(window, len(df), horizon):
        past = slice(i - window + 1, i + 1)
        H, nu = estimate_rfsv(ls[past])
        scale = np.nanmean(r2[past]) / np.mean(gk[past])          # GK misses overnight moves
        f = rfsv_forecast_variance(ls[past], H, nu, horizon=horizon) * scale
        rough[i] = math.sqrt(252 * f) * 100                         # vol points
        naive[i] = math.sqrt(252 * np.nanmean(r2[i - horizon + 1:i + 1])) * 100
        Hs[i], nus[i] = H, nu
    return (pd.Series(rough, df.index), pd.Series(naive, df.index), pd.Series(Hs, df.index),
            pd.Series(nus, df.index))


def main(d):
    df = load(d)
    rough, naive, Hs, _ = forecasts(df)
    first = rough.first_valid_index()
    df = df.loc[first:]
    rough, naive = rough.loc[first:], naive.loc[first:]
    contango = (df["vix3m"].isna() | (df["vix"] <= df["vix3m"])).astype(float)
    strategies = {
        "always short variance": pd.Series(1.0, df.index),
        "naive forecast (trailing 1m realised)": (df["vix"] > naive).astype(float),
        "rough-vol forecast": (df["vix"] > rough).astype(float),
        "contango filter only": contango,
        "rough-vol + contango filter": ((df["vix"] > rough) & (contango > 0)).astype(float),
        # size by the forecast edge: full size when half the implied variance is premium (fixed a priori)
        "rough-vol edge sizing + contango": (((df["vix"] ** 2 - rough ** 2) / df["vix"] ** 2 / 0.5).clip(0, 1) * contango),
    }
    out = {"period": [str(df.index[0].date()), str(df.index[-1].date())], "median_H": float(np.nanmedian(Hs)),
           "forecast_rmse_vol_pts": {}, "results": {}}
    # forecast accuracy for the realised vol of the next 21 days
    t = varswap_backtest(df, pd.Series(1.0, df.index), cost_vol=0)
    rv = t.set_index("entry")["realised_vol"]
    for name, f in (("rough", rough), ("naive", naive), ("vix", df["vix"])):
        e = (f.reindex(rv.index) - rv).dropna()
        out["forecast_rmse_vol_pts"][name] = round(float(np.sqrt(np.mean(e ** 2))), 2)
    split = pd.Timestamp("2011-01-01")
    for name, s in strategies.items():
        tr = varswap_backtest(df, s)
        out["results"][name] = {
            "all": summary(tr),
            "before_2011": summary(tr[tr["entry"] < split]),
            "from_2011": summary(tr[tr["entry"] >= split]),
        }
        tr.to_csv(f"{d}/trades_{name.split(' (')[0].replace(' ', '_').replace('+', 'plus')}.csv", index=False)
    print(json.dumps(out, indent=1))
    json.dump(out, open(f"{d}/varswap_results.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lab_data")

"""Daily Algo Lab signals for the roughcv Terminal.

For each asset: rough-volatility (RFSV) parameters estimated from the last 500 days of daily OHLC,
the rough forecast of next-month realised volatility, the matching implied-volatility index where one
exists, the volatility risk premium (implied minus forecast) and a regime label.  For the S&P 500 it
also runs the variance-swap backtest (lab/run_varswap.py logic) and publishes the equity curves.

Only derived numbers are published (forecasts, parameters, signal labels, backtest P&L), never raw
price series.  Research only, not investment advice.
Writes live/out/lab/signals.json and live/out/lab/backtest.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.lab import estimate_rfsv, garman_klass, rfsv_forecast_variance  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out", "lab")
# symbol, name, group, price ticker, implied-vol index ticker (or None)
ASSETS = [
    ("SPX", "S&P 500", "World indices", "^GSPC", "^VIX"),
    ("NDX", "Nasdaq 100", "World indices", "^NDX", "^VXN"),
    ("RUT", "Russell 2000", "World indices", "^RUT", None),
    ("GLD", "Gold", "Commodities", "GLD", "^GVZ"),
    ("USO", "Crude oil", "Commodities", "USO", "^OVX"),
    ("BTC", "Bitcoin", "Crypto", "BTC-USD", None),
    ("ETH", "Ether", "Crypto", "ETH-USD", None),
]


def fetch(ticker, start="1990-01-01"):
    import yfinance as yf
    d = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d


def rough_state(px, horizon=21, window=500, trading_days=252):
    px = px.dropna(subset=["Open", "High", "Low", "Close"])
    px = px[(px["High"] > px["Low"]) & (px["Open"] > 0)].iloc[-(window + 300):]
    gk = garman_klass(px["Open"], px["High"], px["Low"], px["Close"])
    ls = 0.5 * np.log(gk)
    r2 = np.diff(np.log(px["Close"].to_numpy())) ** 2
    H, nu = estimate_rfsv(ls[-window:])
    scale = np.mean(r2[-window:]) / np.mean(gk[-window:])
    f = rfsv_forecast_variance(ls[-window:], H, nu, horizon=horizon) * scale
    realised_1m = math.sqrt(trading_days * np.mean(r2[-horizon:])) * 100
    # vol percentile of the forecast against the forecast-equivalent history (last ~2 years of 1m realised)
    roll = np.sqrt(trading_days * pd.Series(r2).rolling(horizon).mean().dropna().to_numpy()[-window:]) * 100
    fc = math.sqrt(trading_days * f) * 100
    return {"H": round(H, 3), "nu": round(nu, 3), "forecast_vol_1m": round(fc, 2),
            "realised_vol_1m": round(realised_1m, 2),
            "vol_percentile_2y": round(float((roll < fc).mean() * 100), 1), "as_of": str(px.index[-1].date())}


def regime(state, implied, vix, vix3m):
    if vix is not None and vix3m is not None:
        if vix > vix3m:
            return "stress: VIX curve inverted (short vol filter OFF)"
        return "calm: VIX curve upward sloping (short vol filter ON)"
    p = state["vol_percentile_2y"]
    return "high vol" if p > 80 else "low vol" if p < 20 else "normal vol"


def main():
    os.makedirs(OUT, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    vix = vix3m = None
    try:
        v3 = fetch("^VIX3M", start="2024-01-01")["Close"].dropna()
        vix3m = float(v3.iloc[-1])
    except Exception:
        pass
    rows = []
    for sym, name, group, tk, ivtk in ASSETS:
        try:
            st = rough_state(fetch(tk, start="2022-01-01"), trading_days=365 if group == "Crypto" else 252)
            implied = None
            if ivtk:
                iv = fetch(ivtk, start="2024-01-01")["Close"].dropna()
                implied = round(float(iv.iloc[-1]), 2)
                if sym == "SPX":
                    vix = implied
            vrp = None if implied is None else round(implied - st["forecast_vol_1m"], 2)
            view = ("no listed vol index" if implied is None else
                    "implied rich vs rough forecast" if vrp > 2 else
                    "implied cheap vs rough forecast" if vrp < -2 else "implied fair vs rough forecast")
            rows.append({"symbol": sym, "name": name, "group": group, **st, "implied_vol": implied, "vrp": vrp,
                         "view": view, "regime": regime(st, implied, vix if sym == "SPX" else None,
                                                        vix3m if sym == "SPX" else None)})
        except Exception as e:   # one bad feed must not stop the rest
            rows.append({"symbol": sym, "name": name, "group": group, "error": f"{type(e).__name__}: {e}"[:200]})
    json.dump({"as_of_utc": now, "vix3m": vix3m, "assets": rows,
               "note": "Research only, not investment advice. Free delayed data (Yahoo Finance, unofficial)."},
              open(os.path.join(OUT, "signals.json"), "w"), indent=1)

    # S&P 500 variance-swap backtest (same logic as lab/run_varswap.py), published as P&L only
    tmp = os.path.join(OUT, "_tmp")
    os.makedirs(tmp, exist_ok=True)
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lab"))
        from run_factory import TICKERS
        for fn, tk in TICKERS.items():
            try:
                d = fetch(tk)
            except Exception:
                continue
            if d is None or not len(d):
                continue
            d.index.name = "Date"
            with open(os.path.join(tmp, fn + ".csv"), "w") as fh:   # same layout as yfinance CSVs (2 extra header rows)
                fh.write("Price," + ",".join(d.columns) + "\nTicker" + "," * len(d.columns) + "\nDate" + "," * len(d.columns) + "\n")
                d.to_csv(fh, header=False)
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lab"))
        import run_varswap as rv
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            rv.main(tmp)
        res = json.load(open(os.path.join(tmp, "varswap_results.json")))
        curves = {}
        for f in sorted(os.listdir(tmp)):
            if f.startswith("trades_"):
                t = pd.read_csv(os.path.join(tmp, f))
                curves[f[7:-4]] = {"exit": t["exit"].str[:10].tolist(), "equity": np.round(t["pnl"].cumsum(), 2).tolist()}
        import run_factory as rf
        with contextlib.redirect_stdout(io.StringIO()):
            rf.main(tmp)
        fac = json.load(open(os.path.join(tmp, "factory_results.json")))
        json.dump({"as_of_utc": now, **fac,
                   "method": "Walk-forward on 1-month variance swaps struck at each market's Cboe implied-vol index: every model "
                             "is retrained each year on the past only (first 5 years for training) and trades the next 12 months; "
                             "0.5 vol pt costs; the deflated Sharpe probability corrects for picking the best of the models "
                             "shown. P&L in vol points per unit vega."},
                  open(os.path.join(OUT, "factory.json"), "w"), indent=1)
        import ledger
        assets = {a[0]: a for a in rf.ASSETS}
        led = ledger.update(ledger.fetch_previous(), fac,
                            lambda sym: rv.load(tmp, assets[sym][3], assets[sym][4], None))
        json.dump({"as_of_utc": now, **led,
                   "method": "Live, out-of-sample record: each day's AI decisions are stored before the outcome is known "
                             "and scored one month later (variance-swap P&L, vol points per unit vega, 0.5 vol pt cost). "
                             "Each run retrains on all data and the adaptive model re-weights the experts by realised P&L."},
                  open(os.path.join(OUT, "ledger.json"), "w"), indent=1)
        json.dump({"as_of_utc": now, **res, "curves": curves,
                   "method": "1-month S&P 500 variance swaps struck at the VIX, 0.5 vol pt cost, non-overlapping, "
                             "rough parameters re-estimated monthly from the past 500 days (no look-ahead). "
                             "P&L in vol points per unit vega notional."},
                  open(os.path.join(OUT, "backtest.json"), "w"), indent=1)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("lab signals written", now)


if __name__ == "__main__":
    main()

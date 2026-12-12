"""Delayed-data demo: calibrate rough Bergomi to today's index option smile.

Runs on a schedule in GitHub Actions (see .github/workflows/live.yml) and writes
live/out/<symbol>.json with the fitted parameters, the fitted smile per maturity
and market implied vols computed from mid quotes.  Sources are free, delayed and
unofficial (Yahoo Finance via yfinance for SPX; the NSE website option chain
for NIFTY and BANKNIFTY), so the output is for demonstration only.  Raw bid/ask
prices are not written out.

Usage: python live/fetch_calibrate.py SPX NIFTY BANKNIFTY
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.calibrate import black_iv, calibrate  # noqa: E402
from roughcv.surrogate import default  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
TARGET_T = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5)   # maturities to pick (years), nearest available
MAX_PER_EXPIRY = 30
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def pick_expiries(expiries, now):
    """expiries: list of (label, datetime).  Choose the nearest to each target T in [0.1, 2]."""
    cand = [(lab, (d - now).total_seconds() / (365.25 * 86400)) for lab, d in expiries]
    cand = [(lab, T) for lab, T in cand if 0.1 <= T <= 2.0]
    chosen = []
    for t in TARGET_T:
        if not cand:
            break
        lab, T = min(cand, key=lambda c: abs(math.log(c[1] / t)))
        if (lab, T) not in chosen and abs(math.log(T / t)) < 0.35:
            chosen.append((lab, T))
    return sorted(chosen, key=lambda c: c[1])


def smile_from_chain(K, cb, ca, pb, pa, T):
    """Strike arrays with call/put bid/ask (NaN if missing) -> forward, discount, OTM quotes.

    Forward and discount factor from put-call parity on near-the-money strikes:
    C - P = D (F - K), a straight line in K (least squares on mids)."""
    cm, pm = 0.5 * (cb + ca), 0.5 * (pb + pa)
    ok = np.isfinite(cm) & np.isfinite(pm) & (cb > 0) & (pb > 0)
    if ok.sum() < 3:
        raise ValueError("not enough two-sided strikes for put-call parity")
    Kk, y = K[ok], (cm - pm)[ok]
    # use the strikes where |C - P| is smallest (closest to the money)
    near = np.argsort(np.abs(y))[: max(3, min(10, len(y)))]
    A = np.column_stack([np.ones(len(near)), -Kk[near]])
    (a, D), *_ = np.linalg.lstsq(A, y[near], rcond=None)
    if not 0.8 < D <= 1.05:
        D = 1.0
        a = np.median(y[near] + Kk[near])
    F = a / D
    quotes = []
    for i in range(len(K)):
        put = K[i] < F
        b, s = (pb[i], pa[i]) if put else (cb[i], ca[i])
        if not (np.isfinite(b) and np.isfinite(s)) or b <= 0 or s < b or (s - b) > 0.5 * (s + b):
            continue
        mid = 0.5 * (b + s)
        iv = black_iv(mid, F, K[i], T, D, "put" if put else "call")
        if not np.isfinite(iv):
            continue
        ivb = black_iv(b, F, K[i], T, D, "put" if put else "call")
        iva = black_iv(s, F, K[i], T, D, "put" if put else "call")
        half = 0.5 * (iva - ivb) if np.isfinite(ivb) and np.isfinite(iva) else 0.01
        quotes.append({"T": T, "K": float(K[i]), "iv": float(iv), "spread": float(max(half, 0.0025))})
    # thin to at most MAX_PER_EXPIRY strikes, evenly in log-moneyness
    if len(quotes) > MAX_PER_EXPIRY:
        idx = np.unique(np.linspace(0, len(quotes) - 1, MAX_PER_EXPIRY).round().astype(int))
        quotes = [quotes[j] for j in idx]
    return F, D, quotes


def fetch_spx():
    import yfinance as yf
    tk = yf.Ticker("^SPX")
    now = dt.datetime.now(dt.timezone.utc)
    exps = [(e, dt.datetime.strptime(e, "%Y-%m-%d").replace(hour=21, tzinfo=dt.timezone.utc)) for e in tk.options]
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    out = []
    for lab, T in pick_expiries(exps, now):
        ch = tk.option_chain(lab)
        c = ch.calls.set_index("strike")[["bid", "ask"]]
        p = ch.puts.set_index("strike")[["bid", "ask"]]
        j = c.join(p, how="inner", lsuffix="_c", rsuffix="_p").sort_index()
        j = j[(j.index > 0.5 * spot) & (j.index < 1.5 * spot)]
        K = j.index.to_numpy(float)
        out.append((lab, T, *smile_from_chain(K, *(j[col].to_numpy(float) for col in ("bid_c", "ask_c", "bid_p", "ask_p")), T)))
        time.sleep(0.5)
    return {"symbol": "SPX", "name": "S&P 500 index options", "source": "Yahoo Finance via yfinance (delayed, unofficial)",
            "spot": spot, "currency": "USD"}, out


def fetch_nse(symbol):
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
                      "Referer": "https://www.nseindia.com/option-chain"})
    s.get("https://www.nseindia.com/option-chain", timeout=20)
    r = s.get(f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}", timeout=20)
    r.raise_for_status()
    rec = r.json()["records"]
    spot = float(rec["underlyingValue"])
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = dt.datetime.now(dt.timezone.utc)
    exps = [(e, dt.datetime.strptime(e, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=ist)) for e in rec["expiryDates"]]
    out = []
    for lab, T in pick_expiries(exps, now):
        rows = [x for x in rec["data"] if x.get("expiryDate") == lab and "CE" in x and "PE" in x]
        rows.sort(key=lambda x: x["strikePrice"])
        K = np.array([float(x["strikePrice"]) for x in rows])
        g = lambda side, f: np.array([float(x[side].get(f) or np.nan) for x in rows])
        keep = (K > 0.6 * spot) & (K < 1.4 * spot)
        arr = [a[keep] for a in (K, g("CE", "bidprice"), g("CE", "askPrice"), g("PE", "bidprice"), g("PE", "askPrice"))]
        try:
            out.append((lab, T, *smile_from_chain(*arr, T)))
        except ValueError:
            continue
    names = {"NIFTY": "NIFTY 50 index options", "BANKNIFTY": "NIFTY Bank index options"}
    return {"symbol": symbol, "name": names.get(symbol, symbol), "source": "NSE website option chain (delayed, unofficial)",
            "spot": spot, "currency": "INR"}, out


def run(symbol):
    meta, slices = fetch_spx() if symbol == "SPX" else fetch_nse(symbol)
    quotes, forwards = [], {}
    for lab, T, F, D, q in slices:
        quotes += q
        forwards[T] = F
    if len({q["T"] for q in quotes}) < 2:
        raise ValueError("fewer than two usable maturities")
    S0 = meta["spot"]
    fit = calibrate(quotes, S0=S0, forwards=forwards, xi_mode="per_maturity")
    sg = default()
    p = fit["params"]
    mats = []
    for lab, T, F, D, q in slices:
        key = f"{T:g}"
        if key not in p["xi"]:
            continue
        xi = p["xi"][key]
        zg = np.linspace(sg.z_range[0] * 0.9, sg.z_range[1] * 0.9, 41)
        X = np.column_stack([np.tile([p["H"], min(max(p["eta"], 0.5), 3.0), p["rho"], xi, T], (len(zg), 1)), zg])
        m, s = sg.predict_rows(X)
        hw = sg.half_width(X, s, 95)
        used = [x for x in fit["quotes"] if x["T"] == T and "model_iv" in x]
        mats.append({"expiry": lab, "T": T, "forward": F,
                     "model": {"moneyness": (np.exp(zg * math.sqrt(xi * T))).round(5).tolist(),
                               "iv": m.round(5).tolist(), "band95": hw.round(5).tolist()},
                     "market": {"moneyness": [round(x["K"] / F, 5) for x in used],
                                "iv": [round(x["market_iv"], 5) for x in used]},
                     "rmse_vol_pts": float(np.sqrt(np.mean([x["residual_vol_pts"] ** 2 for x in used]))) if used else None})
    return {**meta, "as_of_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "params": p, "stderr": fit["stderr"], "H_interval95": fit["H_interval95"],
            "rmse_vol_pts": fit["rmse_vol_pts"], "n_quotes_used": fit["n_quotes_used"], "warnings": fit["warnings"],
            "fit_ms": round(fit["fit_ms"]), "maturities": mats,
            "note": "Delayed, unofficial data for demonstration only. Not investment advice."}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    status = {}
    for sym in sys.argv[1:] or ["SPX", "NIFTY", "BANKNIFTY"]:
        try:
            res = run(sym)
            with open(os.path.join(OUT, f"{sym.lower()}.json"), "w") as f:
                json.dump(res, f, separators=(",", ":"))
            status[sym] = f"ok ({res['n_quotes_used']} quotes, {len(res['maturities'])} maturities)"
        except Exception as e:  # keep the previous file; report the failure
            traceback.print_exc()
            status[sym] = f"failed: {type(e).__name__}: {e}"[:300]
        print(sym, status[sym], flush=True)
    with open(os.path.join(OUT, "status.json"), "w") as f:
        json.dump({"as_of_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "status": status}, f)

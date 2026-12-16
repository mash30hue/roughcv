"""Append this run's fitted rough Bergomi parameters to the public dataset (one row per symbol per fit).

Only fitted parameters are published (never raw quotes). The CSV lives in live/out/dataset/ and is carried
over between runs by the workflow, so it grows over time:
https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/dataset/rough_vol_params.csv
"""
import csv
import glob
import json
import os
import sys

OUT = os.path.join(os.path.dirname(__file__), "out")
CSV = os.path.join(OUT, "dataset", "rough_vol_params.csv")
COLS = ["as_of_utc", "symbol", "group", "H", "H_lo95", "H_hi95", "eta", "rho", "xi_short", "xi_long",
        "rmse_vol_pts", "n_quotes", "n_maturities", "model", "quote_type"]


def main(symbols):
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    seen = set()
    if os.path.exists(CSV):
        with open(CSV) as f:
            seen = {(r["as_of_utc"], r["symbol"]) for r in csv.DictReader(f)}
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        for path in sorted(glob.glob(os.path.join(OUT, "*.json"))):
            sym = os.path.basename(path)[:-5].upper()
            if sym == "STATUS" or (symbols and sym not in symbols):
                continue
            d = json.load(open(path))
            if (d.get("as_of_utc"), d.get("symbol")) in seen or "params" not in d:
                continue
            p = d["params"]
            xi = p["xi"] if isinstance(p["xi"], dict) else {"0": p["xi"]}
            ks = sorted(xi, key=float)
            hi = d.get("H_interval95") or [None, None]
            w.writerow({"as_of_utc": d["as_of_utc"], "symbol": d["symbol"], "group": d.get("group", ""),
                        "H": round(p["H"], 5), "H_lo95": hi[0] and round(hi[0], 5), "H_hi95": hi[1] and round(hi[1], 5),
                        "eta": round(p["eta"], 5), "rho": round(p["rho"], 5),
                        "xi_short": round(xi[ks[0]], 6), "xi_long": round(xi[ks[-1]], 6),
                        "rmse_vol_pts": round(d.get("rmse_vol_pts", float("nan")), 4), "n_quotes": d.get("n_quotes_used"),
                        "n_maturities": len(d.get("maturities", [])), "model": d.get("model", "rbergomi"),
                        "quote_type": d.get("quote_type", "")})


if __name__ == "__main__":
    main({s.upper() for s in sys.argv[1:]})

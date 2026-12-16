"""Run the AI strategy factory on S&P 500 variance (walk-forward) and print/save the results.

Usage: python lab/run_factory.py DATA_DIR   (GSPC.csv, VIX.csv, VIX3M.csv as for run_varswap.py)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_varswap import forecasts, load  # noqa: E402

from roughcv.lab.factory import build_table, deflated_sharpe, latest_decision, sharpe, walk_forward  # noqa: E402


def main(d):
    df = load(d)
    rough, naive, Hs, nus = forecasts(df)
    table = build_table(df, rough, naive, Hs, nus)
    res, tri = walk_forward(table)
    out = {"n_decisions": len(table), "test_period": [str(res["gbm"]["entry"].iloc[0].date()), str(res["gbm"]["exit"].iloc[-1])[:10]],
           "rules_tried_per_search": tri["n_trials"], "models": {}}
    # Walk-forward results are already out of sample, so the only selection left is picking the best of
    # these models: deflate every Sharpe for that many trials (Bailey and Lopez de Prado).
    oos = [t["pnl"].mean() / t["pnl"].std(ddof=1) for t in res.values()]
    n_models, sr_var = len(res), float(np.var(oos))
    for k, t in res.items():
        p = t["pnl"].to_numpy()
        eq = np.cumsum(p)
        out["models"][k] = {"sharpe": round(sharpe(p), 2), "mean_pnl": round(float(p.mean()), 2),
                            "worst": round(float(p.min()), 1), "max_drawdown": round(float(np.max(np.maximum.accumulate(eq) - eq)), 1),
                            "avg_position": round(float(t["position"].mean()), 2),
                            "deflated_sharpe_prob": round(deflated_sharpe(p, n_models, sr_var), 3),
                            "last_rule": t["rule"].iloc[-1] if k == "rules" else "",
                            "curve": {"exit": [str(x)[:10] for x in t["exit"]], "equity": np.round(eq, 2).tolist(),
                                      "pos": np.round(t["position"].to_numpy(), 2).tolist(),
                                      "pnl": np.round(p, 2).tolist()}}
    out["today"] = latest_decision(build_table(df, rough, naive, Hs, nus, include_today=True))
    json.dump(out, open(os.path.join(d, "factory_results.json"), "w"), indent=1)
    for k, v in out["models"].items():
        print(f"{k:18s} sharpe {v['sharpe']:5.2f} worst {v['worst']:7.1f} maxDD {v['max_drawdown']:6.1f} "
              f"avgpos {v['avg_position']:.2f} DSR {v['deflated_sharpe_prob']}  {v['last_rule']}")
    print(out["test_period"], "rules tried per search", out["rules_tried_per_search"])
    print("today", json.dumps(out["today"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lab_data")

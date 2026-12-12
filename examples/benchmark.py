"""Reproduce the shape of Paper 05's Monte Carlo tables with roughcv."""
import time

from roughcv import RoughBergomi, price

for H in (0.1, 0.45):
    m = RoughBergomi(H=H, n_steps=64)
    print(f"\nH = {H}")
    for payoff, feats, lvl in [("log", "signature", 3), ("log", "signature", 5),
                               ("call", "signature", 5), ("call", "hedge", 0),
                               ("call", "hybrid", 5)]:
        t0 = time.time()
        r = price(m, payoff, features=feats, level=max(lvl, 1), n_fit=40_000, n_test=20_000)
        lo, hi = r.ci95
        print(f"{payoff:5s} {feats:9s} N={lvl}  feats={r.n_features:4d}  leftover={100*r.variance_fraction:6.2f}%  "
              f"price={r.price:.5f} [{lo:.5f},{hi:.5f}]  plain se={r.plain_stderr:.5f}  ({time.time()-t0:.0f}s)")

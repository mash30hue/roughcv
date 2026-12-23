"""Training labels for the American put surrogate under rough Bergomi.

For each parameter set (H, eta, rho, xi, T, r) one set of Monte Carlo paths is simulated and
reused (common random numbers) for every strike.  The American put is priced by
Longstaff-Schwartz with 50 equally spaced exercise dates on a 200-step simulation (a lower bound: the policy regresses
on the spot only, as is standard).  The label is the early-exercise premium in units of its
model-free upper bound,

    y = (American - European) / (K (1 - exp(-r T)))   in [0, 1],

with both prices from the same test paths, so most Monte Carlo noise cancels.  The European
part is then supplied by the rough Bergomi surrogate at serving time.

Strikes: K = F exp(z sqrt(xi T)), F = S0 exp(r T), z on a 9-point grid in [-3, 3].
Resumable: progress is saved every 25 sets to OUT.partial.npz.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.american import price_american  # noqa: E402
from roughcv.models import RoughBergomi  # noqa: E402

BOX = {"H": (0.02, 0.45), "eta": (0.5, 4.0), "rho": (-0.95, 0.5), "xi": (0.01, 0.36), "r": (0.005, 0.10)}
T_LO, T_HI = 1.0 / 52, 2.0
Z = np.linspace(-3.0, 3.0, 9)
N_STEPS, EVERY = 200, 4   # simulate on 200 steps, exercise on every 4th: 50 dates


class _Replay:
    """Simulate once, then replay the same paths for every strike."""

    def __init__(self, model, r):
        self.model, self.r, self.cache, self.i = model, r, [], 0

    def simulate(self, n, rng):
        if self.i < len(self.cache):
            out = self.cache[self.i]
        else:
            d = dict(self.model.simulate(n, rng))
            t = np.asarray(d["t"], dtype=float)
            d["S"] = d["S"] * np.exp(self.r * t)[None, :]
            out = {"S": d["S"][:, ::EVERY], "t": t[::EVERY]}
            self.cache.append(out)
        self.i += 1
        return out


def sample(n, seed):
    from scipy.stats import qmc
    u = qmc.Sobol(6, seed=seed).random(n)
    p = {k: lo + (hi - lo) * u[:, j] for j, (k, (lo, hi)) in enumerate(BOX.items())}
    p["T"] = np.exp(np.log(T_LO) + (np.log(T_HI) - np.log(T_LO)) * u[:, 5])
    return p


def label(H, eta, rho, xi, T, r, n_paths, seed):
    rep = _Replay(RoughBergomi(H=H, eta=eta, rho=rho, xi=xi, S0=1.0, T=T, n_steps=N_STEPS), r)
    F = np.exp(r * T)
    cap_unit = 1.0 - np.exp(-r * T)
    y, se = np.empty(len(Z)), np.empty(len(Z))
    for j, z in enumerate(Z):
        K = F * np.exp(z * np.sqrt(xi * T))
        rep.i = 0
        res = price_american(rep, lambda S, K=K: np.maximum(K - S, 0.0), n_fit=n_paths, n_test=n_paths,
                             r=r, seed=seed)
        amer = max(res.price, K - 1.0)       # immediate exercise is always available
        # raw (unclipped) label so regression stays unbiased near 0 and 1; clipped at serving time
        y[j] = (amer - res.european_price) / (K * cap_unit)
        se[j] = res.stderr / (K * cap_unit)
    return y, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paths", type=int, default=20000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = sample(a.n, a.seed)
    idx = np.arange(a.shard, a.n, a.shards)
    part = a.out + ".partial.npz"
    X, Y, SE, done = [], [], [], set()
    if os.path.exists(part):
        d = np.load(part)
        X, Y, SE, done = list(d["X"]), list(d["Y"]), list(d["SE"]), set(d["done"].tolist())
    t0 = time.time()
    for c, i in enumerate(idx):
        if i in done:
            continue
        args = [float(p[k][i]) for k in ("H", "eta", "rho", "xi", "T", "r")]
        y, se = label(*args, n_paths=a.paths, seed=int(a.seed * 100003 + i))
        for z, yj, sj in zip(Z, y, se):
            X.append(args + [z]); Y.append(yj); SE.append(sj)
        done.add(int(i))
        if len(done) % 25 == 0:
            np.savez(part, X=np.array(X), Y=np.array(Y), SE=np.array(SE), done=np.array(sorted(done)))
            print(f"{len(done)}/{len(idx)} sets, {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, X=np.array(X), Y=np.array(Y), SE=np.array(SE))
    if os.path.exists(part):
        os.remove(part)
    print("done", a.out, len(Y))


if __name__ == "__main__":
    main()

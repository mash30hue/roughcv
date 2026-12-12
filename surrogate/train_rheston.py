"""Train the rough Heston implied-vol surrogate (ensemble of small MLPs) from gen_rheston.py labels.

Labels are semi-closed-form prices (no Monte Carlo noise), so the conformal residuals measure model error only.
Inputs (7): H, log lam~, log theta~, log nu~, rho, log V0~, z, each mapped to [-1, 1] by the training range,
where ~ are the exactly time-scaled parameters (see gen_rheston.py). Target: log(total vol / sqrt(w)).
Exports an .npz served by roughcv.surrogate_rheston with numpy only.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from train import conformal  # noqa: E402

LOGS = [False, True, True, True, False, True, False]


def features(X6, z):
    """Raw scaled params (n, 6) and z (n,) -> unnormalised feature matrix (n, 7)."""
    F = np.column_stack([X6, z])
    for j, lg in enumerate(LOGS):
        if lg:
            F[:, j] = np.log(F[:, j])
    return F


def rows(d, idx):
    X, Y, Z = d["X"][idx], d["Y"][idx], d["Z"]
    n, nz = Y.shape
    X6 = np.repeat(X, nz, axis=0)
    z = np.tile(Z, n)
    y = Y.reshape(-1)
    g = np.repeat(np.asarray(idx), nz)
    ok = np.isfinite(y)
    return features(X6[ok], z[ok]), y[ok], g[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="surrogate/data_rheston_train.npz")
    ap.add_argument("--out", default="roughcv/data/rheston_surrogate.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--level", type=float, default=0.95)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    d = dict(np.load(a.data))
    perm = np.random.default_rng(a.seed).permutation(len(d["X"]))
    ntr, nca = int(0.8 * len(perm)), int(0.1 * len(perm))
    Ftr, ytr, _ = rows(d, perm[:ntr])
    Fca, yca, gca = rows(d, perm[ntr:ntr + nca])
    Fte, yte, gte = rows(d, perm[ntr + nca:])
    lo, hi = Ftr.min(0), Ftr.max(0)
    pad = 0.02 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    S = lambda F: (2.0 * (F - lo) / (hi - lo) - 1.0).astype(np.float32)  # noqa: E731
    Str, Sca, Ste = S(Ftr), S(Fca), S(Fte)

    import train as T
    T.mlp = lambda width, depth, _d=7: nn.Sequential(  # 7 inputs instead of 5
        *sum([[nn.Linear(_d if i == 0 else width, width), nn.SiLU()] for i in range(depth)], []), nn.Linear(width, 1))
    Sca_t = torch.from_numpy(Sca)

    def log(net, ep):
        with torch.no_grad():
            p = net(Sca_t).squeeze(-1).numpy()
        print(f"  epoch {ep:4d}  cal RMSE (log units) {np.sqrt(np.mean((p - yca) ** 2)):.5f}", flush=True)

    w = np.ones_like(ytr, dtype=np.float32)
    nets = [T.fit(Str, ytr.astype(np.float32), w, a.epochs, a.seed + 100 * (e + 1), a.width, a.depth, log)
            for e in range(a.members)]

    def pred(Sx):
        with torch.no_grad():
            P = np.stack([n(torch.from_numpy(Sx)).squeeze(-1).numpy() for n in nets])
        return P.mean(0), P.std(0)

    # conformal on iv ratio scale: |exp(y) - exp(mean)| / (exp(mean) * (std + eps)), Mondrian by z bin
    eps = 5e-4
    zb = np.array([-1.5, 1.5])
    m, s = pred(Sca)
    score = np.abs(np.exp(yca) - np.exp(m)) / (np.exp(m) * (s + eps))
    bin_ca = np.digitize(Fca[:, 6], zb)
    q = []
    for b in range(len(zb) + 1):
        sc = score[bin_ca == b]
        nb = len(np.unique(gca[bin_ca == b]))   # finite-sample correction at the group level
        q.append(conformal(sc, min(1.0, a.level * (1 + 1.0 / max(nb, 1)))))
    q = np.array(q)

    mt, st = pred(Ste)
    rel = np.abs(np.exp(yte) - np.exp(mt)) / np.exp(yte)
    cover = (np.abs(np.exp(yte) - np.exp(mt)) <= q[np.digitize(Fte[:, 6], zb)] * np.exp(mt) * (st + eps)).mean()
    print(f"TEST: median rel iv err {100 * np.median(rel):.3f}%  p95 {100 * np.quantile(rel, 0.95):.3f}%  "
          f"max {100 * rel.max():.2f}%  coverage {100 * cover:.1f}%  q {np.round(q, 2)}", flush=True)

    out = {"lo": lo, "hi": hi, "logs": np.array(LOGS), "members": np.array(a.members), "n_layers": np.array(a.depth + 1),
           "eps": np.array(eps), "q": q, "z_bins": zb, "box": d["box"], "t_range": d["t_range"],
           "z_range": np.array([d["Z"].min(), d["Z"].max()]), "level": np.array(a.level)}
    for e, net in enumerate(nets):
        lin = [mm for mm in net if isinstance(mm, nn.Linear)]
        for li, mm in enumerate(lin):
            out[f"W{e}_{li}"] = mm.weight.detach().numpy().T.copy()
            out[f"b{e}_{li}"] = mm.bias.detach().numpy().copy()
    np.savez_compressed(a.out, **out)
    print("saved", a.out, math.prod(lo.shape))


if __name__ == "__main__":
    main()

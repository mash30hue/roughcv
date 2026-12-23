"""Train the American put early-exercise-premium surrogate (rough Bergomi) from gen_american.py labels.

Inputs (7): H, log eta, rho, log xi, log T, r, z, mapped to [-1, 1].  Target: y = EEP / (K (1 - e^{-rT})),
a number in [0, 1] (labels are raw Monte Carlo values, so they can stray slightly outside).
Conformal band: |y - mean| / (std + eps), Mondrian by z bin, finite-sample corrected at the group level.
The test set has 200k-path labels whose own noise is part of the residual, so coverage is conservative.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from train import conformal  # noqa: E402

LOGS = [False, True, False, True, True, False, False]
BOX = np.array([[0.02, 0.45], [0.5, 4.0], [-0.95, 0.5], [0.01, 0.36], [0.005, 0.10]])
T_RANGE = np.array([1.0 / 52, 2.0])
Z_RANGE = np.array([-3.0, 3.0])


def feats(X):
    F = X.astype(float).copy()   # columns H, eta, rho, xi, T, r, z
    F = F[:, [0, 1, 2, 3, 4, 5, 6]]
    for j, lg in enumerate(LOGS):
        if lg:
            F[:, j] = np.log(F[:, j])
    return F


def load(paths):
    X, Y, SE = [], [], []
    for p in paths:
        d = np.load(p)
        X.append(d["X"]); Y.append(d["Y"]); SE.append(d["SE"])
    return np.concatenate(X), np.concatenate(Y), np.concatenate(SE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="surrogate/data_amer_train_*.npz")
    ap.add_argument("--test", default="surrogate/data_amer_test.npz")
    ap.add_argument("--out", default="roughcv/data/american_surrogate.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher", help="earlier model: pretrain on its predictions, then fine-tune on the labels. The early-exercise "
                    "premium changes little between simulation schemes, so far fewer new labels are needed")
    ap.add_argument("--level", type=float, default=0.95)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    X, Y, SE = load(sorted(glob.glob(a.train)))
    nz = 9
    groups = np.arange(len(Y)) // nz
    ng = groups.max() + 1
    perm = np.random.default_rng(a.seed).permutation(ng)
    cal_g = set(perm[: int(0.15 * ng)].tolist())
    is_cal = np.array([g in cal_g for g in groups])
    F = feats(X)
    lo, hi = F.min(0), F.max(0)
    pad = 0.02 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    S = lambda G: (2.0 * (G - lo) / (hi - lo) - 1.0).astype(np.float32)  # noqa: E731
    Str, ytr = S(F[~is_cal]), Y[~is_cal].astype(np.float32)
    # labels are noisy where K (1 - e^{-rT}) is tiny (short T, low r): weight by inverse label variance
    wtr = 1.0 / (SE[~is_cal] ** 2 + 0.003 ** 2)
    wtr = (wtr / wtr.mean()).astype(np.float32)
    # calibrate bands on precise labels only, so they measure the network's error, not label noise
    good = is_cal & (SE < 0.02)
    Sca, yca, gca, zca = S(F[good]), Y[good], groups[good], X[good, 6]

    import train as T
    T.mlp = lambda width, depth, _d=7: nn.Sequential(
        *sum([[nn.Linear(_d if i == 0 else width, width), nn.SiLU()] for i in range(depth)], []), nn.Linear(width, 1))
    Sca_t = torch.from_numpy(Sca)

    def log(net, ep):
        with torch.no_grad():
            p = net(Sca_t).squeeze(-1).numpy()
        print(f"  epoch {ep:4d}  cal RMSE {np.sqrt(np.mean((p - yca) ** 2)):.5f}", flush=True)

    if a.teacher:
        from scipy.stats import qmc
        from roughcv.surrogate_american import AmericanSurrogate
        u = qmc.Sobol(7, seed=a.seed).random(2 ** 17)
        raw = np.column_stack([BOX[:4, 0] + u[:, :4] * (BOX[:4, 1] - BOX[:4, 0]),
                               np.exp(np.log(T_RANGE[0]) + u[:, 4] * np.log(T_RANGE[1] / T_RANGE[0])),
                               BOX[4, 0] + u[:, 5] * (BOX[4, 1] - BOX[4, 0]), Z_RANGE[0] + u[:, 6] * (Z_RANGE[1] - Z_RANGE[0])])
        yt = AmericanSurrogate(a.teacher)._forward(raw)[0].astype(np.float32)
        Sp, one = S(feats(raw)), np.ones(len(yt), np.float32)
        nets = []
        for e in range(a.members):
            net = T.fit(Sp, yt, one, 120, a.seed + 100 * (e + 1), a.width, a.depth, log)
            opt = torch.optim.Adam(net.parameters(), lr=5e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
            Xt_, yt_, wt_ = map(torch.from_numpy, (Str, ytr, wtr))
            g = torch.Generator().manual_seed(a.seed + e)
            for ep in range(1, a.epochs + 1):
                for b in torch.randperm(len(Xt_), generator=g).split(2048):
                    opt.zero_grad()
                    torch.mean(wt_[b] * (net(Xt_[b]).squeeze(-1) - yt_[b]) ** 2).backward()
                    opt.step()
                sch.step()
                if ep % 25 == 0:
                    log(net, ep)
            nets.append(net)
    else:
        nets = [T.fit(Str, ytr, wtr, a.epochs, a.seed + 100 * (e + 1), a.width, a.depth, log) for e in range(a.members)]

    def pred(Sx):
        with torch.no_grad():
            P = np.stack([np.clip(n(torch.from_numpy(Sx)).squeeze(-1).numpy(), 0, 1) for n in nets])
        return P.mean(0), P.std(0)

    eps = 0.01
    zb = np.array([-0.5, 1.0])
    m, s = pred(Sca)
    score = np.abs(yca - m) / (s + eps)
    b_ca = np.digitize(zca, zb)
    q = np.array([conformal(score[b_ca == b], min(1.0, a.level * (1 + 1.0 / max(len(np.unique(gca[b_ca == b])), 1))))
                  for b in range(len(zb) + 1)])

    if glob.glob(a.test):
        Xt, Yt, SEt = load(sorted(glob.glob(a.test)))
        mt, st = pred(S(feats(Xt)))
        r, T_ = Xt[:, 5], Xt[:, 4]
        K = np.exp(r * T_) * np.exp(Xt[:, 6] * np.sqrt(Xt[:, 3] * T_))
        unit = K * (1 - np.exp(-r * T_))
        err = np.abs(mt - Yt) * unit          # price units (S0 = 1)
        ok = SEt < 0.02
        cov = (np.abs(mt - Yt) <= q[np.digitize(Xt[:, 6], zb)] * (st + eps))[ok].mean()
        noise = SEt * unit
        print(f"test label noise (price units) median {np.median(noise):.2e}; precise rows {100 * ok.mean():.0f}%")
        print(f"TEST (S0=1): EEP abs err median {np.median(err):.2e} p95 {np.quantile(err, .95):.2e} "
              f"max {err.max():.2e}; y err median {np.median(np.abs(mt - Yt)):.4f}; coverage {100 * cov:.1f}%  q {np.round(q, 2)}",
              flush=True)

    out = {"lo": lo, "hi": hi, "logs": np.array(LOGS), "members": np.array(a.members), "n_layers": np.array(a.depth + 1),
           "eps": np.array(eps), "q": q, "z_bins": zb, "box": BOX, "t_range": T_RANGE, "z_range": Z_RANGE,
           "level": np.array(a.level)}
    for e, net in enumerate(nets):
        lin = [mm for mm in net if isinstance(mm, nn.Linear)]
        for li, mm in enumerate(lin):
            out[f"W{e}_{li}"] = mm.weight.detach().numpy().T.copy()
            out[f"b{e}_{li}"] = mm.bias.detach().numpy().copy()
    np.savez_compressed(a.out, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()

"""Train the rough Bergomi implied-vol surrogate (ensemble of small MLPs).

Skeleton drafted by Gemini (G10) from a spec, reviewed and tightened by Claude.
Training needs PyTorch; the exported .npz is served by roughcv.surrogate with
numpy only.

Error bars: split-conformal on held-out parameter vectors, normalised by the
ensemble spread: |iv - mean| <= q * (std + eps) holds for a fraction >= level
of unseen (theta, T, z) drawn like the calibration set.  Residuals are taken
against Monte Carlo labels, so label noise makes the band conservative.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.surrogate import Surrogate, bins, scale_inputs  # noqa: E402


def rows(d, idx, groups=False):
    th, iv, se = d["theta"][idx][:, :4], d["iv"][idx], d["se"][idx]
    n, nT, nz = iv.shape
    T = np.broadcast_to(d["T"][idx][:, :, None], iv.shape)
    z = d["z"][idx]
    P = np.broadcast_to(th[:, None, None, :], (n, nT, nz, 4))
    X = np.concatenate([P, T[..., None], z[..., None]], axis=-1).reshape(-1, 6)
    y, s = iv.reshape(-1), se.reshape(-1)
    ok = np.isfinite(X).all(1) & np.isfinite(y) & np.isfinite(s) & (y > 0) & (s <= 0.01)
    if groups:
        g = np.broadcast_to(np.asarray(idx)[:, None, None], iv.shape).reshape(-1)
        return X[ok], y[ok], s[ok], g[ok]
    return X[ok], y[ok], s[ok]


def mlp(width, depth):
    layers, d = [], 5
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 1))


def fit(Xs, ys, w, epochs, seed, width, depth, log=None):
    torch.manual_seed(seed)
    net = mlp(width, depth)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    X, y, W = map(torch.from_numpy, (Xs, ys, w))
    n, g = len(X), torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 4096):
            b = perm[i:i + 4096]
            opt.zero_grad()
            loss = torch.mean(W[b] * (net(X[b]).squeeze(-1) - y[b]) ** 2)
            loss.backward()
            opt.step()
        sch.step()
        if log and ep % 25 == 0:
            log(net, ep)
    return net


def conformal(scores, level):
    """Empirical quantile at `level` (already finite-sample corrected by the caller)."""
    n = len(scores)
    k = min(n, max(1, math.ceil(n * level)))
    return float(np.sort(scores)[k - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="surrogate/data_train2.npz")
    ap.add_argument("--out", default="roughcv/data/rbergomi_surrogate.npz")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", default="v2", help="v3: scaling ranges taken from the data and stored with the model")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    d = dict(np.load(a.data))
    box = d["box"]
    perm = np.random.default_rng(a.seed).permutation(len(d["theta"]))
    ntr = int(round(0.85 * len(perm)))
    Xtr, ytr, setr = rows(d, perm[:ntr])
    Xca, yca, seca, gca = rows(d, perm[ntr:], groups=True)
    scaling = None
    if a.version != "v2":
        def rng_of(v):
            lo, hi = float(v.min()), float(v.max())
            pad = 0.02 * (hi - lo)
            return (lo - pad, hi + pad)
        scaling = {"eta": rng_of(np.log(Xtr[:, 1] * Xtr[:, 4] ** Xtr[:, 0])), "v": rng_of(np.log(Xtr[:, 3] * Xtr[:, 4])),
                   "z": (float(d["z_range"][0]), float(d["z_range"][1]))}
        print("scaling", scaling, flush=True)
    Str, Sca = scale_inputs(Xtr, box, scaling=scaling), scale_inputs(Xca, box, scaling=scaling)
    # soft weighting only (Gemini's review: the 0.002 floor starved the wings)
    w = (1.0 / (1.0 + (setr / ytr / 0.02) ** 2)).astype(np.float32)
    ytr_s = np.log(ytr / np.sqrt(Xtr[:, 3])).astype(np.float32)
    Sca_t = torch.from_numpy(Sca)

    def log(net, ep):
        with torch.no_grad():
            p = np.sqrt(Xca[:, 3]) * torch.exp(net(Sca_t).squeeze(-1)).numpy()
        print(f"  epoch {ep:4d}  cal RMSE {100 * np.sqrt(np.mean((p - yca) ** 2)):.4f} vol pts", flush=True)

    nets = []
    for e in range(a.members):
        print(f"member {e}", flush=True)
        nets.append(fit(Str, ytr_s, w, a.epochs, a.seed + 100 * (e + 1), a.width, a.depth, log))

    out = {"box": box.astype(np.float32), "t_range": d["t_range"], "z_range": d["z_range"], "members": np.array(a.members),
           "n_layers": np.array(a.depth + 1), "eps": np.array(5e-4),
           "n_paths": d["n_paths"], "n_steps": d["n_steps"], "version": np.array(a.version)}
    if scaling:
        for k, v in scaling.items():
            out[f"scale_{k}"] = np.array(v)
        out["z_bins"] = np.array([-1.5, 1.5])
    for e, net in enumerate(nets):
        lin = [m for m in net if isinstance(m, nn.Linear)]
        for l, m in enumerate(lin):
            out[f"W{e}_{l}"] = m.weight.detach().numpy().T.copy()
            out[f"b{e}_{l}"] = m.bias.detach().numpy().copy()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out)

    # calibrate with the numpy runtime itself (what the server will run)
    sg = Surrogate(a.out, calibrated=False)
    m, s = sg.predict_rows(Xca)
    with torch.no_grad():
        tm = np.mean([np.sqrt(Xca[:1000, 3]) * torch.exp(n(Sca_t[:1000]).squeeze(-1)).numpy() for n in nets], axis=0)
    assert np.max(np.abs(tm - m[:1000])) < 1e-5, "numpy runtime does not match torch"
    sc = np.abs(yca - m) / (s + 5e-4)
    b = bins(Xca, sg.z_bins)
    for lev in (0.68, 0.95, 0.99):
        qs = []
        for k in range(6):
            mk = b == k
            # finite-sample level counted in parameter vectors (rows of one vector are dependent)
            ng = len(np.unique(gca[mk]))
            qs.append(conformal(sc[mk], min(1.0, math.ceil((ng + 1) * lev) / ng)))
        out[f"q{int(lev * 100)}"] = np.array(qs)
        print(f"q{int(lev * 100)} by bin:", np.round(qs, 3), flush=True)
    np.savez_compressed(a.out, **out)
    r = np.abs(yca - m) * 100
    print(f"calibration: median {np.median(r):.4f}, p95 {np.percentile(r, 95):.4f}, max {r.max():.4f} vol pts; "
          f"size {os.path.getsize(a.out) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

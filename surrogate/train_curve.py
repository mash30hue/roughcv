"""Train the forward-curve correction ensemble on top of the flat rough Bergomi model.

Target: delta = log(iv_MC(curve)) - log(iv_flat(xibar)); inputs: flat model's 5 scaled inputs + 3 DCT
contrasts.  Conformal bands on a separate high-path calibration set, Mondrian bins as the flat model.
Usage: python surrogate/train_curve.py --data surrogate/data_curve_train.npz --cal surrogate/data_curve_cal.npz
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
from roughcv.surrogate import bins, default  # noqa: E402
from roughcv.surrogate_curve import CurveSurrogate, contrasts, features  # noqa: E402


def rows(d, idx=None):
    th, iv, se, sh = d["theta"], d["iv"], d["se"], d["shape"]
    if idx is not None:
        th, iv, se, sh = th[idx], iv[idx], se[idx], sh[idx]
    n, nz = iv.shape
    X = np.column_stack([np.repeat(th, nz, 0), np.tile(d["z"], n)])
    C = np.repeat(contrasts(sh), nz, 0)
    g = np.repeat(np.arange(n), nz)
    y, s = iv.reshape(-1), se.reshape(-1)
    ok = np.isfinite(y) & np.isfinite(s) & (y > 0) & (s <= 0.01)
    return X[ok], C[ok], y[ok], s[ok], g[ok]


def mlp(width, depth):
    layers, d = [], 8
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    out = nn.Linear(d, 1)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", default="roughcv/data/rbergomi_curve_surrogate.npz")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--recal", action="store_true", help="keep the trained weights, redo the conformal calibration")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    base = default()
    d = dict(np.load(a.data))
    X, C, y, s, _ = rows(d)
    m0, _ = base.predict_rows(X)
    tgt = np.log(y / m0).astype(np.float32)
    w = (1.0 / (1.0 + (s / y / 0.02) ** 2)).astype(np.float32)
    S = torch.from_numpy(features(X, C, base))
    T, W = torch.from_numpy(tgt), torch.from_numpy(w)
    c_max = float(np.max(np.abs(C)))
    out = {"members": np.array(a.members), "n_layers": np.array(a.depth + 1), "eps": np.array(5e-4),
           "c_max": np.array(c_max)}
    if a.recal:
        old = dict(np.load(a.out))
        out = {k: v for k, v in old.items() if not k.startswith("q")}
    for e in range(0 if a.recal else a.members):
        torch.manual_seed(100 + e)
        net = mlp(a.width, a.depth)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)
        gen = torch.Generator().manual_seed(e)
        for ep in range(1, a.epochs + 1):
            perm = torch.randperm(len(S), generator=gen)
            for i in range(0, len(S), 4096):
                b = perm[i:i + 4096]
                opt.zero_grad()
                loss = torch.mean(W[b] * (net(S[b]).squeeze(-1) - T[b]) ** 2)
                loss.backward()
                opt.step()
            sch.step()
            if ep % 50 == 0:
                print(f"member {e} epoch {ep} train rmse(log iv) {loss.sqrt().item():.5f}", flush=True)
        lin = [m for m in net if isinstance(m, nn.Linear)]
        for l, m in enumerate(lin):
            out[f"W{e}_{l}"] = m.weight.detach().numpy().T.copy()
            out[f"b{e}_{l}"] = m.bias.detach().numpy().copy()
    np.savez_compressed(a.out, **out)
    sg = CurveSurrogate(a.out, base=base, calibrated=False)
    import time
    while not os.path.exists(a.cal):          # the calibration set may still be generating
        time.sleep(30)
    dc = dict(np.load(a.cal))
    Xc, Cc, yc, sc_, gc = rows(dc)
    mc, sp = sg.predict_rows(Xc, Cc)
    score = np.abs(yc - mc) / (sp + 5e-4)
    b = bins(Xc, base.z_bins)
    for lev in (0.68, 0.95, 0.99):
        qs = []
        for k in range(6):
            mk = b == k
            ng = max(1, len(np.unique(gc[mk])))
            lv = min(1.0, math.ceil((ng + 1) * lev) / ng)
            srt = np.sort(score[mk])
            qs.append(float(srt[min(len(srt), max(1, math.ceil(len(srt) * lv))) - 1]) if len(srt) else 10.0)
        out[f"q{int(lev * 100)}"] = np.array(qs)
    np.savez_compressed(a.out, **out)
    m_flat, _ = base.predict_rows(Xc)
    r_c, r_f = np.abs(yc - mc) * 100, np.abs(yc - m_flat) * 100
    print(f"cal: curve model median {np.median(r_c):.4f} p95 {np.percentile(r_c, 95):.4f} | flat-xibar model median "
          f"{np.median(r_f):.4f} p95 {np.percentile(r_f, 95):.4f} vol pts | label noise {100 * np.median(sc_):.4f}")


if __name__ == "__main__":
    main()

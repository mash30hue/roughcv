"""Two physics examples with the same engine.

1. Overdamped Langevin particle in a double-well potential U(x) = (x^2-1)^2:
   dX = -U'(X) dt + sqrt(2 / beta) dW. Quantity: time-averaged energy.
2. Anomalous diffusion: Riemann-Liouville fBm with H = 0.25 (subdiffusive).
   Quantity: mean exp(-Y_T^2) (a Gaussian "survival" observable).
"""
import numpy as np

from roughcv import SDE, VolterraGaussian, estimate

beta = 2.0
lang = SDE(drift=lambda t, x: -4 * x * (x**2 - 1),
           diffusion=lambda t, x: np.full((len(x), 1, 1), np.sqrt(2 / beta)),
           x0=np.array([0.5]), T=1.0, n_steps=64)
energy = lambda sim: ((sim["X"][:, :-1, 0] ** 2 - 1) ** 2).mean(axis=1)
for N in (2, 4):
    r = estimate(lang, energy, level=N, n_fit=30_000, n_test=20_000)
    print(f"Langevin  N={N}: {r.price:.5f} +/- {1.96*r.stderr:.5f}  leftover={100*r.variance_fraction:.2f}%  speed-up {r.speedup:.0f}x")

fbm = VolterraGaussian.riemann_liouville(0.25, n_steps=64)
surv = lambda sim: np.exp(-sim["X"][:, -1, 0] ** 2)
for N in (2, 4):
    r = estimate(fbm, surv, level=N, n_fit=30_000, n_test=20_000)
    print(f"fBm H=.25 N={N}: {r.price:.5f} +/- {1.96*r.stderr:.5f}  leftover={100*r.variance_fraction:.2f}%  speed-up {r.speedup:.0f}x")

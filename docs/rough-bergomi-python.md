---
title: "Rough Bergomi model in Python: simulation and option pricing"
description: "Simulate the rough Bergomi model in Python with NumPy, price options, and see how many time steps you need. Complete runnable code, plus a faster version with the roughcv library."
---

# Rough Bergomi model in Python

This guide simulates the rough Bergomi model from scratch with NumPy, prices calls, and then shows how to get the same answers with far fewer paths using [roughcv](index.md).

## The model

Rough Bergomi (Bayer, Friz and Gatheral 2016) makes variance a function of a rough Gaussian process:

$$
V_t = \xi_0 \exp\!\big(\eta Y_t - \tfrac12 \eta^2 t^{2H}\big), \qquad
Y_t = \sqrt{2H} \int_0^t (t-s)^{H-1/2}\, dW_s ,
$$

$$
\frac{dS_t}{S_t} = \sqrt{V_t}\,\big(\rho\, dW_t + \sqrt{1-\rho^2}\, dW_t^\perp\big).
$$

| Parameter | Meaning | Typical value |
|---|---|---|
| $H$ | Hurst exponent: how rough volatility is. Smaller is rougher | about 0.1 |
| $\eta$ | Volatility of volatility | about 1.9 |
| $\rho$ | Spot-volatility correlation, which sets the skew | about -0.9 |
| $\xi_0$ | Forward variance (volatility squared) | 0.04 is 20% volatility |

## Simulate it from scratch

$Y$ and $W$ are jointly Gaussian, so they can be drawn exactly on a time grid from their covariance matrix. Only the stock price needs a time discretisation.

```python
import numpy as np
from scipy.special import hyp2f1

def simulate_rough_bergomi(H=0.1, eta=1.9, rho=-0.9, xi=0.04, T=1.0, n=100, paths=50_000, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / n
    t = np.arange(1, n + 1) * dt
    s, u = np.minimum.outer(t, t), np.maximum.outer(t, t)
    # Volterra process Y_t = sqrt(2H) * int_0^t (t - r)^(H - 1/2) dW_r and Brownian motion W, jointly
    yy = 2 * H * s ** (H + 0.5) * u ** (H - 0.5) / (H + 0.5) * hyp2f1(0.5 - H, 1.0, H + 1.5, s / u)
    yw = np.sqrt(2 * H) / (H + 0.5) * (t[:, None] ** (H + 0.5) - np.maximum(t[:, None] - t, 0) ** (H + 0.5))
    cov = np.block([[yy, yw], [yw.T, s]])
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(2 * n))
    G = rng.standard_normal((paths, 2 * n)) @ L.T
    Y, W = G[:, :n], G[:, n:]
    V = xi * np.exp(eta * Y - 0.5 * eta**2 * t ** (2 * H))
    V = np.column_stack([np.full(paths, xi), V[:, :-1]])          # variance at the start of each step
    dW = np.diff(W, axis=1, prepend=0.0)
    dB = rho * dW + np.sqrt(1 - rho**2) * np.sqrt(dt) * rng.standard_normal((paths, n))
    return np.exp(np.cumsum(np.sqrt(V) * dB - 0.5 * V * dt, axis=1))

if __name__ == "__main__":
    S = simulate_rough_bergomi(T=0.5)
    for K in (0.9, 1.0, 1.1):
        c = np.maximum(S[:, -1] - K, 0)
        print(f"K={K}: {c.mean():.4f} +/- {1.96 * c.std() / np.sqrt(len(c)):.4f}")
```

Output:

```text
K=0.9: 0.1200 +/- 0.0007
K=1.0: 0.0472 +/- 0.0005
K=1.1: 0.0074 +/- 0.0002
```

The exact method needs a Cholesky factor of size 2n, which is fine up to about a thousand steps. For longer grids use the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017).

## How many time steps do you need?

More than you may expect. These are implied volatilities for $H=0.1$, $\eta=1.9$, $\rho=-0.9$, $\xi_0=0.04$, $T=0.5$, from 200,000 paths with the exact simulation above:

| Steps | K = 0.9 | K = 1.0 | K = 1.1 |
|---|---|---|---|
| 50 | 21.1% | 16.8% | 13.2% |
| 100 | 21.2% | 16.8% | 13.0% |
| 200 | 21.2% | 16.8% | 12.9% |
| 400 | 21.3% | 16.8% | 12.8% |

At the money, 50 steps are enough. Out-of-the-money calls converge slowly.

!!! warning "Watch the first cell of the kernel"
    The kernel $(t-s)^{H-1/2}$ blows up at $s=t$. Schemes that replace it by a single number on the last time step (the hybrid scheme with $\kappa=0$) lose variance of order $\Delta t^{2H}$, which hardly shrinks when $H$ is small. In the example above such a scheme gives 12.25% at K = 1.1 even with 400 steps. roughcv 1.8 and earlier used that scheme too. Since version 1.9 the weights are matched so that the variance of $Y_t$ is exact at every grid point, and the instant model was retrained on a finer simulation (2,048 steps, with the first cell simulated exactly); it gives 12.7% here.

## Fewer paths with control variates

```bash
pip install roughcv
```

```python
from roughcv import RoughBergomi, price

r = price(RoughBergomi(H=0.1), payoff="call", strike=1.0, features="adapted+hedge", level=3)
print(f"price   {r.price:.5f}")
print(f"95% CI  {r.ci95[0]:.5f} to {r.ci95[1]:.5f}")
print(f"speedup {r.speedup:.0f}x fewer paths than plain Monte Carlo")
```

```text
price   0.06417
95% CI  0.06387 to 0.06447
speedup 12x fewer paths than plain Monte Carlo
```

The method is explained in [Concepts](concepts.md). To fit the model to market quotes, see [Greeks and calibration](calibration.md).

## Questions

**What is the difference between Bergomi and rough Bergomi?** The classical Bergomi model drives variance with ordinary mean-reverting factors. Rough Bergomi uses a fractional kernel with $H<1/2$, which reproduces the steep short-dated skew with very few parameters.

**Is there a closed-form price?** No. Rough Bergomi is priced by simulation or by a model trained on simulations. [Rough Heston](rough-heston-python.md) has a semi-closed form.

## References

- Bayer, Friz and Gatheral (2016), *Pricing under rough volatility*, Quantitative Finance 16(6).
- Bennedsen, Lunde and Pakkanen (2017), *Hybrid scheme for Brownian semistationary processes*, Finance and Stochastics 21(4).
- McCrickerd and Pakkanen (2018), *Turbocharging Monte Carlo pricing for the rough Bergomi model*, Quantitative Finance 18(11).

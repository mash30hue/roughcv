---
title: "Rough Heston model in Python: option prices and implied volatility"
description: "Price options under the rough Heston model in Python in milliseconds with the characteristic function. Runnable code, parameter guide and a convergence check."
---

# Rough Heston model in Python

Rough Heston keeps the main advantage of the classical Heston model: its characteristic function can be computed, so European options need no simulation. This guide prices a whole smile in a few lines.

## The model

$$
V_t = V_0 + \int_0^t \frac{(t-s)^{H-1/2}}{\Gamma(H+\frac12)}\Big(\lambda(\theta - V_s)\,ds + \nu\sqrt{V_s}\,dW_s\Big),
\qquad dS_t = S_t\sqrt{V_t}\,dB_t, \quad d\langle B,W\rangle_t=\rho\,dt .
$$

With $H = 1/2$ this is the classical Heston model. El Euch and Rosenbaum (2019) showed that the characteristic function of $\log S_T$ solves a fractional Riccati equation.

## Price a smile

```bash
pip install roughcv
```

```python
import numpy as np
from roughcv.rough_heston_cf import rough_heston_prices, implied_vol

K = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
p = rough_heston_prices(K, H=0.1, lam=0.3, theta=0.04, nu=0.3, rho=-0.7, V0=0.04, T=0.5)
iv = implied_vol(p, K, T=0.5)
for k, a, b in zip(K, p, iv):
    print(f"{k:.1f}  {a:.5f}  {b:.4f}")
```

```text
0.8  0.20841  0.2555
0.9  0.12094  0.2156
1.0  0.04950  0.1756
1.1  0.00999  0.1438
1.2  0.00115  0.1355
```

All five strikes take about 20 milliseconds on one CPU core. The code solves the fractional Riccati equation with a fractional Adams scheme and inverts the characteristic function with the Lewis (2001) formula.

## Is it converged?

Raising the number of time steps for the Riccati equation from 200 to 800 changes none of these implied volatilities by more than 0.0005 volatility points:

| Steps | K = 0.8 | K = 1.0 | K = 1.2 |
|---|---|---|---|
| 200 | 25.5487% | 17.5571% | 13.5505% |
| 400 | 25.5488% | 17.5572% | 13.5502% |
| 800 | 25.5489% | 17.5573% | 13.5501% |

## Rough Heston or rough Bergomi?

| | Rough Heston | [Rough Bergomi](rough-bergomi-python.md) |
|---|---|---|
| European options | characteristic function | simulation |
| Path-dependent options | simulation | simulation |
| Parameters | $H,\lambda,\theta,\nu,\rho,V_0$ | $H,\eta,\rho,\xi_0$ |

To fit rough Heston to option quotes, see [Greeks and calibration](calibration.md).

## References

- El Euch and Rosenbaum (2019), *The characteristic function of rough Heston models*, Mathematical Finance 29(1).
- Gatheral, Jaisson and Rosenbaum (2018), *Volatility is rough*, Quantitative Finance 18(6).

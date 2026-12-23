---
title: "Heston Monte Carlo in Python with variance reduction"
description: "Speed up Heston Monte Carlo in Python with control variates and importance sampling: about 29x fewer paths at the money and 165x far out of the money, with runnable code."
---

# Heston Monte Carlo in Python with variance reduction

Plain Monte Carlo wastes most of its paths, above all for out-of-the-money options. This guide prices Heston calls with control variates and importance sampling and shows how many paths they save.

## Code

```bash
pip install roughcv
```

```python
import numpy as np
from roughcv import Heston, price_heston

model = Heston(kappa=1.5, theta=0.04, sigma=0.5, rho=-0.7, v0=0.04, T=1.0)

for K in (1.0, 1.2, 1.4):
    r = price_heston(model, lambda sim, K=K: np.maximum(sim["S"][:, -1] - K, 0))
    print(K, f"{r.price:.6f}", f"{r.speedup:.0f}x fewer paths")
```

| Strike | Price | 95% interval | Paths saved |
|---|---|---|---|
| 1.0 | 0.07049 | 0.07025 to 0.07072 | 29x |
| 1.2 | 0.00687 | 0.00680 to 0.00695 | 33x |
| 1.4 | 0.000431 | 0.000423 to 0.000440 | 165x |

"Paths saved" compares variance per path. It does not include the extra work per path, which is reported separately on the [benchmarks page](https://roughcv.onrender.com/benchmarks).

## How it works

- **Control variates.** Moments of the log price and of its time average are known exactly in the Heston model. The simulated moments miss them by a known amount, and that error is used to correct the option price.
- **Importance sampling.** For out-of-the-money options the paths are tilted towards the strike and reweighted, so many more of them pay off.
- **Honest intervals.** Coefficients are fitted on a separate pilot sample and then frozen, so fitting them adds no bias to the price.

`price_heston` tries both on a small pilot and picks the better one. The remaining error is the usual time discretisation, controlled by `n_steps` (200 by default).

For plain European options an exact formula is faster still: see [Heston and SABR](classic.md). Use Monte Carlo for path-dependent payoffs or as a check. [Concepts](concepts.md) has the details.

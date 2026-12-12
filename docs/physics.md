# Physics use cases

The engine is model-agnostic: any SDE (`SDE`) or Gaussian Volterra process (`VolterraGaussian`)
driven by Brownian motion works with `estimate()`.

## Langevin particle in a double well

$dX_t = -U'(X_t)\,dt + \sqrt{2/\beta}\,dW_t$ with $U(x) = (x^2-1)^2$; quantity: time-averaged energy.

```python
import numpy as np
from roughcv import SDE, estimate

lang = SDE(drift=lambda t, x: -4 * x * (x**2 - 1),
           diffusion=lambda t, x: np.full((len(x), 1, 1), 1.0), x0=np.array([0.5]))
energy = lambda s: ((s["X"][:, :-1, 0] ** 2 - 1) ** 2).mean(axis=1)

def ito(s):  # zero-mean Ito integrals as extra features
    x, dW = s["X"][:, :-1, 0], s["dW"][:, :, 0]
    return np.stack([(x * dW).sum(1), (x**3 * dW).sum(1)], 1), np.zeros(2)

r = estimate(lang, energy, level=4, extra_features=ito)
```

## Subdiffusion: fractional Brownian motion

```python
from roughcv import VolterraGaussian, estimate
import numpy as np

fbm = VolterraGaussian.riemann_liouville(H=0.25)
r = estimate(fbm, lambda s: np.exp(-s["X"][:, -1, 0] ** 2), level=4)
```

| Problem | Features | Leftover variance | Speed-up |
|---|---|---|---|
| Double-well Langevin, energy | signature level 4 | 37% | 3x |
| Double-well Langevin, energy | signature 4 + Ito | 26% | 4x |
| fBm H=0.25, E exp(-Y_T^2) | signature level 4 | 18% | 6x |

## Self-exciting events

The Hawkes module applies to aftershock sequences, neuron spike trains and photon counts as well
as order books (see `/v1/estimate/hawkes`).

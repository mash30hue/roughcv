# Heston and SABR

Exact, fast formulas for the two models most desks quote. No AI model is needed: both are already fast.

| Endpoint | What it does | Speed |
|---|---|---|
| `POST /v1/instant/heston` | Heston prices and implied vols (characteristic function + Lewis formula, 256-node Gauss-Legendre) | about 1 ms for 200 strikes |
| `POST /v1/instant/sabr` | SABR implied vols and prices (Hagan et al. 2002, lognormal expansion, any beta in [0, 1]) | microseconds |
| `POST /v1/calibrate/heston` | fit kappa, theta, sigma, rho, v0 to quotes across up to 12 maturities | under a second |
| `POST /v1/calibrate/sabr` | fit alpha, rho, nu per maturity at fixed beta | milliseconds |

Accuracy: Heston prices match QuantLib's `AnalyticHestonEngine` to 1e-10. Calibration on synthetic quotes
recovers the true parameters exactly; tests in `tests/test_classic.py`.

Calibration takes the same quote format as `/v1/calibrate/rough-bergomi` (iv or price per quote, optional
bid-ask `spread` in vol units used as weights) and returns parameters, standard errors (Jacobian, scaled by
the reduced chi-square when it exceeds 1), residuals per quote, and warnings for parameters at the edge of
their range. Heston also reports whether the Feller condition 2 kappa theta >= sigma^2 holds.

Notes: the Hagan formula can produce negative densities deep in the wings for long maturities and large nu;
use it as the market convention it is. SABR is a single-maturity model, so each maturity is fitted separately.

```python
import roughcv.classic as c
iv = c.heston_iv(F=100, K=[90, 100, 110], T=0.5, kappa=1.5, theta=0.04, sigma=0.6, rho=-0.7, v0=0.03)
fit = c.calibrate_heston(quotes, S0=100)          # quotes: [{"T":..., "K":..., "iv":...}, ...]
```

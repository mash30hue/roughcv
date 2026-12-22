# Awesome rough volatility

A curated, opinionated list of papers, code and data for rough volatility, kept by the roughcv project.
Every entry is checked by hand. Suggestions are welcome as GitHub issues or pull requests.

## Start here

* Gatheral, Jaisson and Rosenbaum (2018), *Volatility is rough*, Quantitative Finance 18(6).
  The paper that started the field: log realised volatility behaves like fractional Brownian motion with H near 0.1.
* Bayer, Friz and Gatheral (2016), *Pricing under rough volatility*, Quantitative Finance 16(6).
  Introduces the rough Bergomi model.
* Bayer, Fukasawa, Friz, Gatheral, Jacquier and Rosenbaum (eds., 2023), *Rough Volatility*, SIAM. A book-length overview.
* [Rough volatility literature list](https://sites.google.com/site/roughvol/home): the community's running bibliography.

## Models and theory

* El Euch and Rosenbaum (2019), *The characteristic function of rough Heston models*, Mathematical Finance 29(1).
* Abi Jaber and El Euch (2019), *Multifactor approximation of rough volatility models*, SIAM Journal on Financial Mathematics 10(2).
* Bayer, Friz, Gassiat, Martin and Stemper (2020), *A regularity structure for rough volatility*, Mathematical Finance 30(3).
* Jacquier, Martini and Muguruza (2018), *On VIX futures in the rough Bergomi model*, Quantitative Finance 18(1).

## Simulation and Monte Carlo

* Bennedsen, Lunde and Pakkanen (2017), *Hybrid scheme for Brownian semistationary processes*, Finance and Stochastics 21(4).
  The standard simulation scheme for rough Bergomi.
* McCrickerd and Pakkanen (2018), *Turbocharging Monte Carlo pricing for the rough Bergomi model*, Quantitative Finance 18(11).
* Sharma (2026), *Signature control variates under rough volatility* (under review). Variance reduction with path signatures,
  implemented in [roughcv](https://github.com/mash30hue/roughcv).
* Sharma (2026), *Discrete hedging under rough volatility: a roughness penalty and its sharp constant* (under review).
  Hedging error with N rebalancing dates decays like N^(-2H) instead of N^(-1).

## Machine learning and calibration

* Horvath, Muguruza and Tomas (2021), *Deep learning volatility*, Quantitative Finance 21(1).
  Neural-network pricing maps for fast calibration.
* roughcv instant models: neural rough Bergomi, rough Heston and American-put pricers with conformal 95% error bands,
  checked against exact pricers every day on the [public accuracy page](https://roughcv.onrender.com/accuracy).

## Code

| Project | What it does |
|---|---|
| [roughcv](https://github.com/mash30hue/roughcv) (`pip install roughcv`) | Rough Bergomi and rough Heston Monte Carlo with variance reduction, AI pricing, calibration, American options, hosted API |
| [rough_bergomi](https://github.com/ryanmccrickerd/rough_bergomi) | Reference Python implementation of the rough Bergomi hybrid scheme |
| [NN-StochVol-Calibrations](https://github.com/amuguruza/NN-StochVol-Calibrations) | Code for *Deep learning volatility* |
| [fbm](https://pypi.org/project/fbm/) | Fractional Brownian motion and fractional Gaussian noise samplers |
| [RoughPy](https://pypi.org/project/roughpy/), [iisignature](https://pypi.org/project/iisignature/), [esig](https://pypi.org/project/esig/) | Path signatures (rough path theory), useful as features and control variates |

## Data

* [Daily fitted rough-volatility parameters](https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/dataset/rough_vol_params.csv):
  H (with 95% interval), eta, rho and forward variance fitted to world index, commodity and crypto option smiles. Free, CSV, updated by a public GitHub Action.
* [Rough Vol Monitor](https://roughcv.onrender.com/monitor): the same fits, live, with smiles and the AI surface.

## Benchmarks

* [roughcv benchmarks](https://roughcv.onrender.com/benchmarks): speed and variance against QuantLib, reproducible from `benchmarks/run.py`.
* [Daily AI accuracy](https://roughcv.onrender.com/accuracy): AI vs exact pricers on fresh random parameters, history as CSV.

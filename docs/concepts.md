# Concepts

## Control variates

Plain Monte Carlo averages $N$ payoffs, so its error falls only like $1/\sqrt N$. A control
variate subtracts features $X$ whose exact mean is known and which move with the payoff $Y$:

$$\hat\mu_{\mathrm{CV}} = \frac1N\sum_{i=1}^N \big(Y_i - \beta^\top (X_i - \mathbb E[X])\big).$$

It is unbiased for any fixed $\beta$. roughcv fits $\beta$ on a separate pilot sample, then
freezes it. The features come from the research: path signatures with exact means, model-adapted
Volterra integrals, delta-hedge martingales, Heston spectral polynomials, compensated Hawkes
martingales and stopped neural integrands.

## Importance sampling

For rare payoffs most paths return zero. Importance sampling simulates under a tilted measure
$\mathbb Q$ where the payoff is common and reweights each path:

$$\mathbb E_{\mathbb P}[f] = \mathbb E_{\mathbb Q}\Big[f\,\frac{d\mathbb P}{d\mathbb Q}\Big].$$

For Heston roughcv uses the Esscher tilt $d\mathbb Q/d\mathbb P = e^{\theta X_T-\Lambda(\theta)}$, with
$\Lambda$ from the Riccati equations; deep out-of-the-money calls need hundreds of times fewer paths.

## Why rough volatility is hard

Measured volatility is rougher than Brownian motion ($H\approx0.1$ instead of $0.5$). Rough models
drive variance with a singular kernel

$$K(t-s) = \frac{(t-s)^{H-1/2}}{\Gamma(H+1/2)},$$

so the variance depends on the whole past (not Markovian): PDE and tree methods break down and
generic control variates converge slowly (rate $N^{-4H}$ for signatures, proved in Paper 05).
Features built from the model's own state remove that penalty.

## American options: a guaranteed price range

Longstaff-Schwartz gives a **lower bound**: any exercise rule is sub-optimal, so its value is at
most the true price. roughcv freezes the rule on a pilot sample and evaluates it on fresh paths,
with stopped neural control variates.

The **upper bound** is the Andersen-Broadie dual. With $L_k$ the value of following the rule from
date $k$ and $C_k = E_k[Z_{\tau_{k+1}}]$ the value of waiting,
$M_{k+1} - M_k = L_{k+1} - C_k$ is a martingale and

$$ V_0 \le E\Big[\max_k \big(Z_k - M_k\big)\Big]. $$

$C_k$ comes from inner simulation, with the stopped discounted spot as an exact-mean control
variate (cross-fitted so it stays unbiased). The gap between the bounds measures how far the
exercise rule is from optimal. Exact Black-Scholes prices in `roughcv.reference` (binomial tree,
FFT Bermudan) check both bounds in the tests.

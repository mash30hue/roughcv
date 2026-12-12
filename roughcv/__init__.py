"""roughcv: Monte Carlo pricing under rough volatility with signature,
hedge and hybrid control variates (Sharma, Paper 05)."""
from .american import AmericanResult, price_american
from .american_dual import DualResult, dual_upper_bound
from .reference import american_bs, bermudan_bs, european_bs
from .estimator import CVResult
from .models import RoughBergomi
from .rough_heston import RoughHeston
from .pricing import price
from .neural import neural_hedge_features, nsd, nsd_width, stopped_payoff
from .hawkes import (HawkesFitResult, HawkesProcess, estimate_hawkes, fit_hawkes, hawkes_features,
                     hawkes_features_batch, simulate_batch)
from .heston import Heston, log_mgf, optimal_tilt, price_heston, simulate_tilted, spectral_features
from .sde import SDE, VolterraGaussian, estimate

__all__ = ["AmericanResult", "price_american", "DualResult", "dual_upper_bound", "american_bs", "bermudan_bs", "european_bs", "neural_hedge_features", "nsd", "nsd_width", "stopped_payoff", "RoughBergomi", "RoughHeston", "price", "CVResult", "SDE", "VolterraGaussian", "estimate", "Heston", "spectral_features", "price_heston", "simulate_tilted", "optimal_tilt", "log_mgf",
           "HawkesProcess", "HawkesFitResult", "fit_hawkes", "hawkes_features", "estimate_hawkes",
           "hawkes_features_batch", "simulate_batch"]
__version__ = "1.3.0"

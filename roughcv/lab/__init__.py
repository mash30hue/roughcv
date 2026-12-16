"""roughcv Algo Lab: rough-volatility forecasts, regime signals and a variance-swap backtester.

Research tools only; nothing here is investment advice.
"""
from .roughvol import garman_klass, estimate_rfsv, rfsv_forecast_variance
from .backtest import varswap_backtest, summary

__all__ = ["garman_klass", "estimate_rfsv", "rfsv_forecast_variance", "varswap_backtest", "summary"]

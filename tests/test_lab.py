import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from roughcv.lab import estimate_rfsv, rfsv_forecast_variance, summary, varswap_backtest  # noqa: E402


def test_rfsv_recovers_roughness_and_level():
    rng = np.random.default_rng(0)
    n, H, nu = 4000, 0.1, 0.3
    # fBM by Cholesky on a short grid is slow; use the Davies-Harte-free spectral proxy: cumulative fGn via FFT
    k = np.arange(n)
    acov = 0.5 * nu ** 2 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    lam = np.fft.rfft(np.r_[acov, acov[-2:0:-1]]).real
    z = rng.standard_normal(2 * n - 2) + 1j * rng.standard_normal(2 * n - 2)
    fgn = np.fft.fft(np.sqrt(np.maximum(np.r_[lam, lam[-2:0:-1]], 0) / (2 * n - 2)) * z).real[:n]
    ls = np.log(0.01) + np.cumsum(fgn)
    Hh, nuh = estimate_rfsv(ls)
    assert abs(Hh - H) < 0.04 and abs(nuh - nu) < 0.08
    f = rfsv_forecast_variance(ls, Hh, nuh, horizon=21)
    assert 0.2 < f / np.exp(2 * ls[-1]) < 5


def test_varswap_accounting():
    idx = pd.bdate_range("2020-01-01", periods=64)
    close = 100 * np.exp(np.r_[0, np.cumsum(np.full(63, 0.01))])   # constant 1% daily moves
    df = pd.DataFrame({"close": close, "vix": 20.0}, index=idx)
    tr = varswap_backtest(df, pd.Series(1.0, idx), cost_vol=0)
    rv = np.sqrt(252) * 0.01 * 100
    assert np.allclose(tr["realised_vol"], rv)
    assert np.allclose(tr["pnl"], (20 ** 2 - rv ** 2) / 40)
    s = summary(tr)
    assert s["trades"] == len(tr) == 3


def test_adaptive_weights_follow_track_record():
    from roughcv.lab.factory import adaptive_weights
    w = adaptive_weights({"good": [1.0] * 20, "bad": [-1.0] * 20, "flat": [0.0] * 20})
    assert w["good"] > w["flat"] > w["bad"] and abs(sum(w.values()) - 1) < 1e-12

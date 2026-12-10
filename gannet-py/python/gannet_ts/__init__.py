"""Fast time-series analysis, backed by the gannet Rust crate.

The functions here take any one-dimensional sequence of numbers (a
list, a NumPy array, a pandas or Polars column) and return plain Python
objects holding NumPy arrays.

For Polars expressions that run inside ``group_by`` and lazy queries,
see :mod:`gannet_ts.polars`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gannet_ts import _internal

__version__ = _internal.__version__

__all__ = [
    "AdfResult",
    "Decomposition",
    "Forecast",
    "adf",
    "auto_arima_forecast",
    "seasonal_naive_forecast",
    "stl",
]


@dataclass(frozen=True)
class Forecast:
    """Point forecasts with a prediction interval, one entry per step."""

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class Decomposition:
    """Trend, seasonal, and residual parts of a series."""

    trend: np.ndarray
    seasonal: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class AdfResult:
    """Result of an augmented Dickey-Fuller test."""

    statistic: float
    p_value: float
    lags_used: int
    n_obs: int
    #: Critical values at the 1%, 5%, and 10% levels.
    critical_values: dict[str, float]
    #: True when the unit root is rejected at the 5% level.
    reject_unit_root: bool


def _series(y) -> np.ndarray:
    values = np.ascontiguousarray(y, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"expected a one-dimensional series, got shape {values.shape}")
    return values


def auto_arima_forecast(y, steps: int, *, period: int = 0, level: float = 95.0) -> Forecast:
    """Pick an ARIMA model by stepwise search and forecast ``steps`` ahead.

    ``period`` is the length of the seasonal cycle (12 for monthly data
    with a yearly pattern). Leave it at 0 for a non-seasonal model.
    ``level`` is the coverage of the prediction interval, in percent.
    """
    return Forecast(*_internal.auto_arima_forecast(_series(y), period, steps, level))


def seasonal_naive_forecast(y, steps: int, *, period: int, level: float = 95.0) -> Forecast:
    """Forecast by repeating the last season. The baseline to beat."""
    return Forecast(*_internal.seasonal_naive_forecast(_series(y), period, steps, level))


def stl(y, period: int) -> Decomposition:
    """STL decomposition into trend, seasonal, and residual."""
    return Decomposition(*_internal.stl(_series(y), period))


def adf(y) -> AdfResult:
    """Augmented Dickey-Fuller test. The null hypothesis is a unit root."""
    statistic, p_value, lags_used, n_obs, critical, reject = _internal.adf(_series(y))
    return AdfResult(
        statistic=statistic,
        p_value=p_value,
        lags_used=lags_used,
        n_obs=n_obs,
        critical_values=dict(zip(("1%", "5%", "10%"), critical)),
        reject_unit_root=reject,
    )

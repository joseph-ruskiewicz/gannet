"""Forecast accuracy metrics."""

from __future__ import annotations

from numpy.typing import ArrayLike

from gannet_ts import _internal
from gannet_ts._common import _series

_NAMES = ("mae", "mse", "rmse", "mape", "smape", "r2_score", "pinball_loss", "mase", "rmsse")


def _score(
    name: str,
    actual: ArrayLike,
    forecast: ArrayLike,
    train: ArrayLike | None = None,
    *,
    period: int = 1,
    q: float = 0.5,
) -> float:
    """A point-forecast metric by name."""
    if name not in _NAMES:
        raise ValueError(f"unknown metric {name!r}; choose from {', '.join(_NAMES)}")
    return _internal.metric(
        name,
        _series(actual),
        _series(forecast),
        None if train is None else _series(train),
        period,
        q,
        95.0,
    )


def mae(actual: ArrayLike, forecast: ArrayLike) -> float:
    """Mean absolute error, in the units of the series."""
    return _score("mae", actual, forecast)


def mse(actual: ArrayLike, forecast: ArrayLike) -> float:
    """Mean squared error."""
    return _score("mse", actual, forecast)


def rmse(actual: ArrayLike, forecast: ArrayLike) -> float:
    """Root mean squared error. Punishes large misses more than
    :func:`mae` does."""
    return _score("rmse", actual, forecast)


def mape(actual: ArrayLike, forecast: ArrayLike) -> float:
    """Mean absolute percentage error, in percent. Misbehaves when the
    series comes near zero."""
    return _score("mape", actual, forecast)


def smape(actual: ArrayLike, forecast: ArrayLike) -> float:
    """Symmetric mean absolute percentage error, in percent, from 0 to
    200."""
    return _score("smape", actual, forecast)


def r2_score(actual: ArrayLike, forecast: ArrayLike) -> float:
    """The share of variance explained. Higher is better, 1 is perfect."""
    return _score("r2_score", actual, forecast)


def mase(actual: ArrayLike, forecast: ArrayLike, train: ArrayLike, *, period: int = 1) -> float:
    """Mean absolute scaled error: :func:`mae` over the in-sample error
    of a seasonal naive forecast on ``train``.

    ``train`` is the series the model was fitted on and ``period`` its
    seasonal period (1 for none). Below 1 beats the naive method. It
    has no units, so it compares across series.
    """
    return _score("mase", actual, forecast, train, period=period)


def rmsse(actual: ArrayLike, forecast: ArrayLike, train: ArrayLike, *, period: int = 1) -> float:
    """Root mean squared scaled error: the squared-error form of
    :func:`mase`, as used in the M5 competition."""
    return _score("rmsse", actual, forecast, train, period=period)


def pinball_loss(actual: ArrayLike, forecast: ArrayLike, q: float) -> float:
    """Pinball (quantile) loss of a forecast of the ``q`` quantile. At
    ``q=0.5`` it is half of :func:`mae`."""
    return _score("pinball_loss", actual, forecast, q=q)


def coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """The share of observations inside their prediction interval, from
    0 to 1. A 95% interval should cover about 0.95."""
    return _internal.metric(
        "coverage", _series(actual), _series(lower), _series(upper), 1, 0.5, 95.0
    )


def winkler_score(
    actual: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, level: float = 95.0
) -> float:
    """Winkler (interval) score: the interval's width plus a fine for
    each miss. Lower is better. ``level`` is the coverage the interval
    was built for, in percent."""
    return _internal.metric(
        "winkler_score", _series(actual), _series(lower), _series(upper), 1, 0.5, level
    )


__all__ = [
    "coverage",
    "mae",
    "mape",
    "mase",
    "mse",
    "pinball_loss",
    "r2_score",
    "rmse",
    "rmsse",
    "smape",
    "winkler_score",
]

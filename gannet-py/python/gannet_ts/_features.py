"""Regressor columns built from the time index or from lags."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from gannet_ts import _internal
from gannet_ts._common import Array, _series


def linear_trend(n: int, *, start: int = 0) -> Array:
    """A straight-line trend: ``start + 1, start + 2, ...`` for ``n``
    rows.

    Build the fitting column with ``start=0`` and the forecast column
    with ``start=len(y)``, and the two line up. The same goes for
    :func:`seasonal_dummies` and :func:`fourier_terms`.
    """
    return _internal.linear_trend(int(n), int(start))


def seasonal_dummies(n: int, period: int, *, start: int = 0) -> Array:
    """Seasonal dummy columns: one 0/1 column per season, leaving out
    the first.

    Returns ``n`` rows and ``period - 1`` columns. Column ``i`` is 1
    where the time index falls in season ``i + 1``. The first season is
    left out so the columns can sit beside an intercept.
    """
    flat = _internal.seasonal_dummies(int(n), int(period), int(start))
    return flat.reshape(int(period) - 1, int(n)).T


def fourier_terms(n: int, period: float, k: int, *, start: int = 0) -> Array:
    """Fourier terms: sine and cosine pairs that trace a smooth
    seasonal pattern.

    Returns ``n`` rows with the columns ``sin(2πjt / period)``,
    ``cos(2πjt / period)`` for ``j = 1..k``. ``period`` need not be
    whole: 365.25 for daily data. ``k`` is at most ``period / 2``. At
    ``k = period / 2`` the last sine is zero at every row and is left
    out, so there are ``2k - 1`` columns.
    """
    flat, columns = _internal.fourier_terms(int(n), float(period), int(k), int(start))
    return flat.reshape(columns, int(n)).T


@dataclass(frozen=True)
class LagMatrix:
    """Lag columns and the values they predict."""

    #: One row per observation with a full history and one column per
    #: lag, in the order the lags were given.
    lags: np.ndarray
    #: The values being predicted: ``y[start:]``.
    target: np.ndarray
    #: Index into ``y`` of the first row, which is the largest lag.
    start: int


def lag_matrix(y: ArrayLike, lags: Iterable[int]) -> LagMatrix:
    """Lag columns from a series, for a regression on its own past.

    Row ``r`` of the column for lag ``k`` holds ``y[start + r - k]``.
    The first ``max(lags)`` observations have no full history and are
    dropped.
    """
    lags = [int(k) for k in lags]
    flat, target, start = _internal.lag_matrix(_series(y), lags)
    return LagMatrix(flat.reshape(len(lags), len(target)).T, target, start)


__all__ = ["LagMatrix", "fourier_terms", "lag_matrix", "linear_trend", "seasonal_dummies"]

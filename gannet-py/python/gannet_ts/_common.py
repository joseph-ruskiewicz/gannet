"""Pieces shared by the modules of the package."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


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


def _series(y: ArrayLike) -> Array:
    """A contiguous float64 array. An input that already is one is
    passed through without a copy."""
    values = np.ascontiguousarray(y, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"expected a one-dimensional series, got shape {values.shape}")
    return values


def _matrix(x: ArrayLike, columns: int | None = None) -> Array:
    """Rows are observations, columns are regressors. A one-dimensional
    input is one regressor."""
    values = np.asarray(x, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"expected a two-dimensional matrix, got shape {values.shape}")
    if columns is not None and values.shape[1] != columns:
        raise ValueError(f"expected {columns} columns, got {values.shape[1]}")
    return values


def _flat(x: np.ndarray) -> Array:
    """Column after column, the layout the extension reads."""
    return np.ascontiguousarray(x.ravel(order="F"))


def _predictors(
    current: ArrayLike | None, legacy: ArrayLike | None, *, future: bool = False
) -> ArrayLike | None:
    if legacy is None:
        return current
    old, new = ("exog_future", "future_predictors") if future else ("exog", "predictors")
    if current is not None:
        raise TypeError(f"pass only one of {new} and {old}")
    warnings.warn(f"{old} is deprecated. Use {new} instead.", DeprecationWarning, stacklevel=3)
    return legacy

"""Pieces shared by the modules of the package."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import wraps
from ._tables import Tables

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Forecast(Tables):
    """Point forecasts with a prediction interval, one entry per step."""

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    dates: np.ndarray | None = None

    def to_numpy(self, *, copy=False):
        """Return point forecasts in horizon order."""
        return self.mean.copy() if copy else self.mean

    def _columns(self):
        axis = (
            {"date": self.dates}
            if self.dates is not None
            else {"step": np.arange(1, len(self.mean) + 1)}
        )
        return dict(axis, mean=self.mean, lower=self.lower, upper=self.upper)

    def _dated(self, source):
        calendar = getattr(source, "_calendar", None)
        if calendar is None:
            return self
        return replace(self, dates=calendar.dates(calendar.length, len(self.mean)))


def dated(method):
    """Carry the training calendar through native and composed model forecasts."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        return method(self, *args, **kwargs)._dated(self)

    return wrapped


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


def _design(data: ArrayLike | None, rows: int, name: str) -> tuple[Array, int]:
    if data is None:
        return np.empty(0, dtype=np.float64), 0
    x = _matrix(data)
    if x.shape[0] != rows:
        raise ValueError(f"{name} needs {rows} rows, got {x.shape[0]}")
    if not x.shape[1]:
        raise ValueError(f"{name} needs at least one column")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains a non-finite value")
    return _flat(x), x.shape[1]


def predictor_names(selection):
    """Normalize a single name or an ordered collection of distinct names."""
    names = (selection,) if isinstance(selection, str) else tuple(selection)
    if not names or not all(isinstance(k, str) for k in names) or len(set(names)) != len(names):
        raise ValueError("predictors must contain distinct column names")
    return names


def _named_matrix(frame, names):
    columns = [np.asarray(frame[k]) for k in names]
    if any(col.ndim != 1 for col in columns):
        raise ValueError("each named predictor must be a single column")
    return np.column_stack(columns)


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


def training_columns(y, selection):
    """Resolve an explicit request for dataset columns, preserving matrix inputs."""
    if isinstance(selection, dict) or hasattr(selection, "columns"):
        labels = getattr(selection, "column_names", getattr(selection, "columns", selection))
        # Integer-indexed frames retain positional matrix semantics.
        if all(isinstance(k, str) for k in labels):
            names = predictor_names(labels)
            return _named_matrix(selection, names), names
    if isinstance(selection, str):
        names = getattr(y, "predictor_names", ()) if selection == "auto" else (selection,)
    elif (
        isinstance(selection, (list, tuple))
        and selection
        and all(isinstance(k, str) for k in selection)
    ):
        names = tuple(selection)
    else:
        return selection, ()
    if not names or not getattr(y, "predictor_names", ()):
        raise ValueError(
            "This series has no named predictors. Pass a numeric matrix or use a dataset with predictor columns."
        )
    return y.predictor_matrix(names), names


def future_columns(fit, future):
    """Use training order and reject a misaligned dated holdout."""
    names = getattr(fit, "_predictor_names", ())
    if hasattr(future, "predictor_matrix"):
        if not names:
            raise ValueError("Fit with named predictors before passing a future dataset.")
        calendar = getattr(fit, "_calendar", None)
        if calendar and (
            future.frequency != calendar.frequency
            or future.start != calendar.start_at(calendar.length)
        ):
            raise ValueError(
                f"Future predictors must start at {calendar.start_at(calendar.length)} and use {calendar.frequency} observations."
            )
        return future.predictor_matrix(names)
    if names and future is None:
        raise ValueError(
            f"Supply future_predictors with one row per step for {', '.join(names)}. Gannet cannot infer future measurements."
        )
    if names and (isinstance(future, dict) or hasattr(future, "columns")):
        available = getattr(future, "column_names", getattr(future, "columns", future))
        if not all(k in available for k in names):
            raise ValueError(f"Future predictors must include {', '.join(names)}.")
        calendar = getattr(fit, "_calendar", None)
        if calendar and "date" in available and "date" not in names:
            supplied = np.asarray(future["date"]).astype("datetime64[us]")
            if not np.array_equal(supplied, calendar.dates(calendar.length, len(supplied))):
                raise ValueError(
                    "Future predictor dates must follow the training calendar in order."
                )
        return _named_matrix(future, names)
    return future

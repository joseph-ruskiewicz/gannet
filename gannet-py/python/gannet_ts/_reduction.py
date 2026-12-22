"""Lag reductions for a single series or a pooled collection of series."""

from __future__ import annotations

import operator
from collections.abc import Iterable
from typing import Any
import numpy as np
from ._common import dated as _dated_forecast

from ._common import Forecast, _series
from ._models import Fit, fit
from ._spec import Model


def positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        n = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def check_request(steps, level, future_predictors):
    if future_predictors is not None:
        raise ValueError("external predictors are not supported by this model")
    if not 0 < level < 100:
        raise ValueError("level must be between 0 and 100")
    return positive(steps, "steps")


class Reduction(Model):
    """An unfitted regression forecaster. Each fit clones the supplied estimator."""

    def __init__(self, estimator, *, lags, strategy, horizon):
        if strategy not in ("recursive", "direct", "multi_output"):
            raise ValueError("strategy must be recursive, direct or multi_output")
        if not callable(getattr(estimator, "fit", None)) or not callable(
            getattr(estimator, "predict", None)
        ):
            raise ValueError("expected a regressor with fit and predict")
        if isinstance(lags, (int, np.integer)):
            lags = range(1, positive(lags, "lags") + 1)
        offsets = tuple(positive(i, "lag") for i in lags)
        if not offsets or len(set(offsets)) != len(offsets):
            raise ValueError("supply distinct positive lags")
        self.name = "reduction"
        self.spec = dict(
            model=self.name,
            estimator=estimator,
            lags=offsets,
            strategy=strategy,
            horizon=positive(horizon, "horizon"),
        )

    def fit(self, y):
        """Clone and train on one series."""
        return fit(y, self)


def make_reduction(
    estimator: Any,
    *,
    lags: int | Iterable[int],
    strategy: str = "recursive",
    horizon: int = 1,
) -> Reduction:
    """Turn a cloneable scikit-learn regressor into a forecaster.

    An integer selects lags 1 through lags. An iterable preserves the specified
    order. Direct and multi_output train for a fixed maximum horizon. Recursive
    models predict one step at a time and can forecast any number of steps.
    Use Bootstrap or Conformal to add intervals.
    """
    return Reduction(estimator, lags=lags, strategy=strategy, horizon=horizon)


def fit_global(series, model: Reduction, *, static_features=None) -> ReductionFit:
    """Pool lag windows across series, fitting shared coefficients.

    Input rows may have different lengths. Static features have one row per
    series and are appended to every lag row for that series. Predictions
    preserve input order and start immediately after each series ends.
    """
    if not isinstance(model, Reduction):
        raise TypeError("fit_global expects a model from make_reduction")
    return ReductionFit(series, model.spec, pooled=True, static=static_features)


class ReductionFit(Fit):
    """A fitted local or global reduction. A panel forecast is series × steps."""

    def __init__(self, series, spec, *, pooled, static=None):
        try:
            from sklearn.base import clone
        except ImportError as exc:
            raise ImportError(
                "install gannet-ts[sklearn] for regression forecasting"
            ) from exc

        self.model = "global" if pooled else "reduction"
        self.pooled = pooled
        self.params = {k: spec[k] for k in ("lags", "strategy", "horizon")}
        self.strategy = spec["strategy"]
        self.lags = np.array(spec["lags"], dtype=np.intp)
        width = int(max(self.lags))
        h = 1 if self.strategy == "recursive" else spec["horizon"]
        rows = [_series(row) for row in series]
        if not rows or any(
            len(row) < width + h or not np.isfinite(row).all() for row in rows
        ):
            raise ValueError(
                "each finite series must have at least max(lags) + training horizon observations"
            )
        self.static = None
        if static is not None:
            z = np.array(static, dtype=float, copy=True)
            if z.ndim != 2 or len(z) != len(rows) or not np.isfinite(z).all():
                raise ValueError("static_features must have one finite row per series")
            self.static = z
        self.history = np.stack([row[-width:] for row in rows])
        # Construct each series separately. No target or feature can span a boundary.
        blocks = []
        for i, row in enumerate(rows):
            windows = np.lib.stride_tricks.sliding_window_view(row, width + 1)
            x = windows[:, width - self.lags]
            if self.static is not None:
                x = np.column_stack(
                    (x, np.broadcast_to(self.static[i], (len(x), self.static.shape[1])))
                )
            blocks.append((x, row[width:]))

        self.estimators = []
        for lead in range(1, h + 1) if self.strategy == "direct" else [h]:
            design = np.concatenate([x[: len(x) - lead + 1] for x, _ in blocks])
            if self.strategy == "multi_output" and h > 1:
                target = np.concatenate(
                    [np.lib.stride_tricks.sliding_window_view(y, h) for _, y in blocks]
                )
            else:
                target = np.concatenate([y[lead - 1 :] for _, y in blocks])
            self.estimators.append(clone(spec["estimator"]).fit(design, target))

        # Report one-step fitted values, including warmup padding.
        outputs = self._predict(
            self.estimators[0],
            np.concatenate([x for x, _ in blocks]),
            h if self.strategy == "multi_output" else 1,
        )[:, 0]
        parts = np.split(outputs, np.cumsum([len(x) for x, _ in blocks])[:-1])
        fitted = [np.r_[np.full(width, np.nan), p] for p in parts]
        residuals = [y - f for y, f in zip(rows, fitted)]
        self.fitted = fitted if pooled else fitted[0]
        self.residuals = residuals if pooled else residuals[0]

    @staticmethod
    def _predict(estimator, x, width):
        result = np.asarray(estimator.predict(x), dtype=float)
        if width == 1 and result.ndim == 1:
            result = result[:, None]
        if result.shape != (len(x), width) or not np.isfinite(result).all():
            raise ValueError(
                "regressor returned a wrong shape or non-finite predictions"
            )
        return result

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        steps = check_request(steps, level, future_predictors)
        if self.strategy != "recursive" and steps > self.params["horizon"]:
            raise ValueError("requested steps exceed fitted horizon")
        n, width = self.history.shape
        history = np.empty((n, width + steps))
        history[:, :width] = self.history
        for i in range(steps):
            x = history[:, width + i - self.lags]
            if self.static is not None:
                x = np.column_stack((x, self.static))
            if self.strategy == "recursive":
                history[:, width + i] = self._predict(self.estimators[0], x, 1)[:, 0]
            elif self.strategy == "direct":
                history[:, width:] = np.column_stack(
                    [self._predict(est, x, 1)[:, 0] for est in self.estimators[:steps]]
                )
                break
            else:
                history[:, width:] = self._predict(
                    self.estimators[0], x, self.params["horizon"]
                )[:, :steps]
                break
        mean = history[:, width:].copy()
        if not self.pooled:
            mean = mean[0]
        return Forecast(mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan))

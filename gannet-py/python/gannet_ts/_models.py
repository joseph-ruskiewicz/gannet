"""Forecasting models, cross-validation splits, and backtesting."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Union

import numpy as np
from ._common import dated as _dated_forecast, training_columns as _training_columns, future_columns as _future_columns
from ._calendar import resolve_period, model_params
from numpy.typing import ArrayLike

from gannet_ts import _internal, _metrics, _spec
from gannet_ts._common import Array, Forecast, _flat, _matrix, _series
from gannet_ts._spec import Model, ModelLike
from gannet_ts._stats import LjungBoxResult

Metric = Union[str, Callable[[np.ndarray, np.ndarray], float]]


def _python_spec(spec):
    if spec["model"] in ("reduction", "bootstrap"):
        return True
    node = spec.get("workflow", spec)
    return ("inner" in node and _python_spec(node["inner"])) or any(
        _python_spec(m) for m in node.get("models", ())
    )


def _forecast(y: ArrayLike, spec: _spec.Spec, steps: int, level: float) -> Forecast:
    if _python_spec(spec):
        return _fit_spec(_series(y), spec).forecast(steps, level=level)._dated(y)
    return Forecast(*_internal.forecast(_series(y), json.dumps(spec), steps, level))._dated(y)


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


def forecast(
    y: ArrayLike, steps: int, model: ModelLike, /, *, level: float = 95.0,
    predictors: ArrayLike | None = None, future_predictors: ArrayLike | None = None,
    **params: Any,
) -> Forecast:
    """Fit ``model`` and forecast ``steps`` ahead.

    ``model`` is a name with its settings as keyword arguments, or a
    :class:`Model`: ``forecast(y, 12, "theta", period=12)``. The named
    functions (:func:`arima_forecast`, :func:`theta_forecast`, ...) do
    the same with the settings spelled out. For ARIMAX or lag regression, pass
    ``predictors`` and ``future_predictors`` as in :func:`arima_forecast`.

    ``level`` is the coverage of the prediction interval, in percent.
    Croston has no interval, so its ``lower`` and ``upper`` are NaN.
    """
    if predictors is not None or future_predictors is not None:
        if predictors is None or future_predictors is None:
            raise ValueError("predictors and future_predictors go together")
        fitted = fit(y, model, predictors=predictors, **params)
        return fitted.forecast(steps, level=level, future_predictors=future_predictors)
    return _forecast(y, _spec.forecast_spec(model, model_params(y, model, params), steps), steps, level)


class Fit:
    """A model fitted to one series: what it estimated, how it tracked
    the data, and forecasts from it.

    ``params`` holds what was estimated, by name. Which names depends
    on the model:

    - ``arima`` and ``auto_arima``: ``order`` as ``[p, d, q]``,
      ``seasonal_order`` as ``[P, D, Q]``, ``period``, the coefficients
      ``ar``, ``ma``, ``seasonal_ar``, ``seasonal_ma``, and
      ``intercept``, each with standard errors under ``*_se``, then
      ``sigma2``, ``log_likelihood``, ``aic``, ``aicc``, ``bic``, and
      ``n_obs``. With predictors, ``beta`` and ``beta_se`` hold the
      regression coefficients and standard errors in input column order.
    - ``holt_winters``: the weights ``alpha``, ``beta``, ``gamma``, and
      ``phi``, the final ``level``, ``trend``, and ``seasonal`` states,
      and ``sse``.
    - ``theta``: ``theta``, ``alpha``, ``initial_level``,
      ``intercept``, ``slope``, and ``sigma``.
    - ``naive``, ``seasonal_naive``, ``drift``, ``historic_average``:
      ``sigma`` and ``slope``.
    - ``croston``: ``alpha``, ``interval_alpha``, ``demand_size``,
      ``interval``, ``probability``, and ``rate``.
    - ``lag_regression``: ``intercept``, ``coefficients``,
      ``std_errors``, ``r_squared``, ``adj_r_squared``, and ``sigma2``.
    - ``stl``: those of its inner model.
    """

    def __init__(self, model: str, inner: _internal.FittedModel) -> None:
        self._inner = inner
        #: The model's name.
        self.model: str = model
        #: What was estimated, by name.
        self.params: dict[str, Any] = inner.details()
        #: One-step-ahead fitted values, one per observation. NaN where
        #: the model has no value yet. An ARIMA repeats the observation
        #: over the rows its differencing uses up, so the residual
        #: there is zero.
        self.fitted: np.ndarray = inner.fitted()
        #: The observations minus ``fitted``.
        self.residuals: np.ndarray = inner.residuals()

    @_dated_forecast
    def forecast(
        self, steps: int, *, level: float = 95.0, future_predictors: ArrayLike | None = None
    ) -> Forecast:
        """Forecast without refitting. A fit with external predictors needs one row of
        future predictors per step, in training column order. Croston
        returns NaN for both interval bounds."""
        future_predictors = _future_columns(self, future_predictors)
        future, count = _design(future_predictors, steps, "future_predictors")
        return Forecast(*self._inner.forecast(int(steps), float(level), future, count))

    def ljung_box(self, lags: int) -> LjungBoxResult:
        """Test ARIMA residuals after warmup, adjusting for fitted coefficients."""
        if not hasattr(self, "_inner"):
            raise ValueError("ljung_box requires an ARIMA fit")
        return LjungBoxResult(*self._inner.ljung_box(lags))

    def save(self, path) -> None:
        """Save this fit for trusted use with the same version of Gannet."""
        from ._persistence import save_model

        save_model(self, path)

    def __repr__(self) -> str:
        return f"Fit(model={self.model!r}, n={len(self.fitted)})"


def fit(
    y: ArrayLike, model: ModelLike, /, *, predictors: ArrayLike | None = None, **params: Any
) -> Fit:
    """Fit ``model`` and keep the result.

    Use this in place of :func:`forecast` to see what a model
    estimated, to check its residuals, or to forecast several horizons
    from one fit::

        f = fit(y, "auto_arima", period=12)
        f.params["order"], f.params["aicc"]
        ljung_box(f.residuals, lags=24)
        f.forecast(12)

    ``model`` is a name with its settings as keyword arguments, or a
    :class:`Model`. For fixed-order ARIMA or lag regression, pass historical ``predictors``
    with one row per observation. See :class:`Fit` for the fitted parameters.
    """
    spec = _spec.model_spec(model, model_params(y, model, params))
    predictors, names = _training_columns(y, predictors)
    fitted = _fit_spec(_series(y), spec, predictors)
    fitted._predictor_names = names
    fitted._calendar = getattr(y, "_calendar", None)
    return fitted


def _fit_spec(values, spec, predictors=None):
    if _python_spec(spec):
        if predictors is not None:
            raise ValueError("external predictors are not supported by this model")
        from ._python_workflow import fit_python

        return fit_python(values, spec)
    history, count = _design(predictors, len(values), "predictors")
    return Fit(
        spec["model"], _internal.fit_model(values, json.dumps(spec), history, count)
    )


def arima_forecast(
    y: ArrayLike,
    steps: int,
    *,
    order: tuple[int, int, int],
    predictors: ArrayLike | None = None,
    future_predictors: ArrayLike | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    include_constant: bool = True,
    method: str = "css",
    level: float = 95.0,
) -> Forecast:
    """Fit an ARIMA model of a given order and forecast ``steps`` ahead.

    ``order`` is ``(p, d, q)``. ``seasonal_order`` is ``(P, D, Q,
    period)``, as in statsmodels. ``method`` is ``"css"`` (conditional
    sum of squares, the default), ``"mle"`` (exact likelihood), or
    ``"css-mle"``. To have the order chosen for you, use
    :func:`auto_arima_forecast`.

    For ARIMAX, pass ``predictors`` with shape (len(y), k) and
    ``future_predictors`` with shape (steps, k), in the same column order.
    A vector represents one predictor. The model jointly estimates the
    regression coefficients and ARIMA errors. Omit the intercept column.
    """
    return forecast(
        y, steps, "arima", order=order, seasonal_order=seasonal_order,
        include_constant=include_constant, method=method, level=level,
        predictors=predictors, future_predictors=future_predictors,
    )


def holt_winters_forecast(
    y: ArrayLike,
    steps: int,
    *,
    period: int | None = None,
    trend: bool = True,
    damped: bool = False,
    seasonal: str = "additive",
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    phi: float | None = None,
    level: float = 95.0,
) -> Forecast:
    """Exponential smoothing with estimated weights.

    With ``period`` of 2 or more the model has a seasonal term
    (Holt-Winters). Without it, it is Holt's linear method, or simple
    exponential smoothing when ``trend`` is false. ``seasonal`` is
    ``"additive"`` or ``"multiplicative"``. ``damped`` flattens the
    trend over the horizon.

    ``alpha``, ``beta``, ``gamma``, and ``phi`` are estimated by least
    squares on the one-step errors. Give a value to hold it fixed.
    """
    spec = _spec.model_spec(
        "holt_winters",
        dict(
            period=resolve_period(y, period, optional=True), trend=trend, damped=damped, seasonal=seasonal,
            alpha=alpha, beta=beta, gamma=gamma, phi=phi,
        ),
    )
    return _forecast(y, spec, steps, level)


def theta_forecast(
    y: ArrayLike,
    steps: int,
    *,
    period: int | None = None,
    theta: float = 2.0,
    alpha: float | None = None,
    dynamic: bool = False,
    seasonal: str = "multiplicative",
    level: float = 95.0,
) -> Forecast:
    """The Theta method, the M3 competition winner.

    With ``period`` of 2 or more the series is seasonally adjusted
    first and the pattern put back on the forecast. ``dynamic=True``
    refits the trend line at every step (the dynamic model of Fiorucci
    et al.), so each in-sample forecast uses only the past. ``alpha``
    is estimated unless given.
    """
    spec = _spec.model_spec(
        "theta", dict(period=resolve_period(y, period, optional=True), theta=theta, alpha=alpha, dynamic=dynamic, seasonal=seasonal)
    )
    return _forecast(y, spec, steps, level)


def naive_forecast(y: ArrayLike, steps: int, *, level: float = 95.0) -> Forecast:
    """Forecast every step as the last observed value."""
    return _forecast(y, {"model": "naive"}, steps, level)


def drift_forecast(y: ArrayLike, steps: int, *, level: float = 95.0) -> Forecast:
    """Extend the straight line from the first value to the last."""
    return _forecast(y, {"model": "drift"}, steps, level)


def historic_average_forecast(y: ArrayLike, steps: int, *, level: float = 95.0) -> Forecast:
    """Forecast every step as the mean of the series."""
    return _forecast(y, {"model": "historic_average"}, steps, level)


def stl_forecast(
    y: ArrayLike,
    steps: int,
    *,
    period: int | None = None,
    model: ModelLike = "auto_arima",
    robust: bool = False,
    seasonal: str = "additive",
    level: float = 95.0,
    **params: Any,
) -> Forecast:
    """Forecast a seasonal series by parts.

    STL removes the seasonal component, ``model`` forecasts what is
    left, and the last seasonal cycle is put back. This is statsmodels'
    ``STLForecast`` and R's ``stlm``.

    ``model`` is the inner model: a name, with its settings as extra
    keyword arguments, or a :class:`Model`. It sees a series with no
    seasonal pattern, so leave its own ``period`` unset::

        stl_forecast(y, 12, period=12, model="arima", order=(1, 1, 0))
        stl_forecast(y, 12, period=12, model="holt_winters")
    """
    spec = _spec.model_spec(
        "stl", dict(period=resolve_period(y, period, cycles=2), model=model, robust=robust, seasonal=seasonal, **params)
    )
    return _forecast(y, spec, steps, level)


def croston_forecast(
    y: ArrayLike,
    steps: int,
    *,
    variant: str = "classic",
    alpha: float = 0.1,
    interval_alpha: float | None = None,
) -> Array:
    """Croston's method for intermittent demand.

    ``y`` holds one value per period: zero for no demand, positive for
    a demand of that size. The forecast is a demand rate per period,
    the same at every step. There are no prediction intervals, so the
    result is a plain array.

    ``variant`` is ``"classic"``, ``"sba"`` (the Syntetos-Boylan
    correction), or ``"tsb"`` (Teunter-Syntetos-Babai, which updates
    every period). ``alpha`` smooths the demand sizes and
    ``interval_alpha`` the gaps between them. It defaults to ``alpha``.
    """
    spec = _spec.model_spec(
        "croston", dict(variant=variant, alpha=alpha, interval_alpha=interval_alpha)
    )
    return _internal.forecast(_series(y), json.dumps(spec), steps, 95.0)[0]


# ---- splitters -------------------------------------------------------------

Split = tuple[slice, slice]


def _length(n: int | ArrayLike) -> int:
    return int(n) if isinstance(n, (int, np.integer)) else len(n)  # type: ignore[arg-type]


def _splits(n: int, train: int, horizon: int, step: int | None, gap: int, window: str) -> list[Split]:
    return [
        (slice(a, b), slice(c, d))
        for a, b, c, d in _internal.splits(n, train, horizon, step, gap, window)
    ]


def expanding_window_split(
    n: int | ArrayLike,
    initial_train: int,
    horizon: int,
    *,
    step: int | None = None,
    gap: int = 0,
) -> list[Split]:
    """Cross-validation folds whose training set grows at each fold.

    Returns ``(train, test)`` pairs of slices into a series of ``n``
    points (pass the length, or the series itself). The first fold
    trains on ``initial_train`` points and every fold tests on the next
    ``horizon``. ``step`` is how far the split point moves between
    folds, ``horizon`` by default. ``gap`` skips that many points
    between training and testing.

    Only folds with a full test window are returned.
    """
    return _splits(_length(n), initial_train, horizon, step, gap, "expanding")


def sliding_window_split(
    n: int | ArrayLike,
    train_size: int,
    horizon: int,
    *,
    step: int | None = None,
    gap: int = 0,
) -> list[Split]:
    """Cross-validation folds whose training set keeps a fixed length
    and slides forward. Otherwise as :func:`expanding_window_split`."""
    return _splits(_length(n), train_size, horizon, step, gap, "sliding")


# ---- backtesting -----------------------------------------------------------


@dataclass(frozen=True)
class BacktestFold:
    """One fold of a backtest."""

    #: Where the fold trained and tested, as slices into the series.
    train: slice
    test: slice
    actual: np.ndarray
    forecast: np.ndarray
    #: Interval bounds, or ``None`` when the backtest ran without ``level``.
    lower: np.ndarray | None
    upper: np.ndarray | None


class Backtest:
    """The result of :func:`backtest`: forecasts for every fold, and
    ways to score them.

    ``actual`` and ``forecast`` have one row per fold and one column
    per step ahead. ``lower`` and ``upper`` have the same shape, or are
    ``None`` when the backtest ran without ``level``.
    """

    def __init__(
        self,
        y: Array,
        folds: list[Split],
        forecast: Array,
        lower: Array | None,
        upper: Array | None,
        level: float | None,
    ) -> None:
        self._y = y
        self._splits = folds
        #: Interval coverage in percent, or ``None``.
        self.level: float | None = level
        self.actual: np.ndarray = np.stack([y[test] for _, test in folds])
        self.forecast: np.ndarray = forecast
        self.lower: np.ndarray | None = lower
        self.upper: np.ndarray | None = upper

    @property
    def folds(self) -> list[BacktestFold]:
        """The folds, earliest first."""
        return [
            BacktestFold(
                train,
                test,
                self.actual[i],
                self.forecast[i],
                None if self.lower is None else self.lower[i],
                None if self.upper is None else self.upper[i],
            )
            for i, (train, test) in enumerate(self._splits)
        ]

    def __len__(self) -> int:
        return len(self._splits)

    def __repr__(self) -> str:
        return f"Backtest(folds={len(self)}, horizon={self.forecast.shape[1]}, level={self.level})"

    def scores(self, metric: Metric = "mae", **options: Any) -> np.ndarray:
        """One score per fold.

        ``metric`` is a name (``"mae"``, ``"mse"``, ``"rmse"``,
        ``"mape"``, ``"smape"``, ``"r2_score"``, ``"pinball_loss"``,
        ``"mase"``, ``"rmsse"``) or a function of ``(actual,
        forecast)``. Options go to the metric: ``q`` for the pinball
        loss, ``period`` for MASE and RMSSE, which scale by each fold's
        own training data.
        """
        if callable(metric):
            return np.array(
                [float(metric(a, f, **options)) for a, f in zip(self.actual, self.forecast)]
            )
        if metric in ("mase", "rmsse"):
            return np.array(
                [
                    _metrics._score(metric, a, f, self._y[train], **options)
                    for a, f, (train, _) in zip(self.actual, self.forecast, self._splits)
                ]
            )
        return np.array(
            [_metrics._score(metric, a, f, **options) for a, f in zip(self.actual, self.forecast)]
        )

    def mean_score(self, metric: Metric = "mae", **options: Any) -> float:
        """The mean of :meth:`scores` over the folds."""
        return float(np.mean(self.scores(metric, **options)))

    def scores_by_horizon(self, metric: Metric = "mae", **options: Any) -> np.ndarray:
        """One score per step ahead, each pooled over the folds. Shows
        how accuracy falls off with the horizon. MASE and RMSSE need
        one training series, so they aren't available here."""
        if not callable(metric):
            if metric in ("mase", "rmsse"):
                raise ValueError(f"{metric} scales by a fold's training data; use `scores`")
            name = metric

            def metric(a: np.ndarray, f: np.ndarray, **options: Any) -> float:
                return _metrics._score(name, a, f, **options)

        actual = np.ascontiguousarray(self.actual.T)
        forecast = np.ascontiguousarray(self.forecast.T)
        return np.array([float(metric(a, f, **options)) for a, f in zip(actual, forecast)])

    def _bounds(self) -> tuple[np.ndarray, np.ndarray, float]:
        if self.lower is None or self.upper is None or self.level is None:
            raise ValueError("the backtest ran without `level`, so it has no intervals")
        return self.lower, self.upper, self.level

    def coverage(self) -> float:
        """The share of test points inside their interval, over all
        folds. Compare it with ``level / 100``."""
        lower, upper, _ = self._bounds()
        return _metrics.coverage(self.actual.ravel(), lower.ravel(), upper.ravel())

    def winkler_score(self) -> float:
        """The Winkler score of the intervals, over all folds: their
        width plus a fine for each miss. Lower is better."""
        lower, upper, level = self._bounds()
        return _metrics.winkler_score(
            self.actual.ravel(), lower.ravel(), upper.ravel(), level=level
        )


def backtest(
    y: ArrayLike,
    model: ModelLike,
    *,
    horizon: int,
    initial_train: int,
    step: int | None = None,
    gap: int = 0,
    window: str = "expanding",
    level: float | None = None,
    predictors: ArrayLike | None = None,
    **params: Any,
) -> Backtest:
    """Refit a model on each cross-validation fold and keep its
    forecasts.

    ``model`` is a name with its settings as extra keyword arguments,
    or a :class:`Model`::

        bt = backtest(y, "theta", horizon=12, initial_train=60, period=12)
        bt.mean_score("smape")

    The folds are those of :func:`expanding_window_split`, or of
    :func:`sliding_window_split` with ``window="sliding"``, where
    ``initial_train`` is the fixed training length. With ``level`` the
    result carries interval bounds, and ``coverage()`` and
    ``winkler_score()`` score them.

    For lag regression or fixed-order ARIMA, pass one row of ``predictors``
    per observation. Each fold uses training rows to fit and known future
    rows through the gap and test window to forecast.

    The STL model has a setting called ``model`` too, so give it as a
    :class:`Model`: ``backtest(y, Model("stl", period=12, model="theta"),
    ...)``.
    """
    spec = _spec.forecast_spec(model, model_params(y, model, params), horizon + gap)
    predictors, _ = _training_columns(y, predictors)
    return _backtest_spec(_series(y), spec, initial_train, horizon, step, gap, window, level, predictors)


def _backtest_spec(y, spec, initial_train, horizon, step, gap, window, level=None, predictors=None):
    if _python_spec(spec):
        if predictors is not None:
            raise ValueError("external predictors are not supported by this model")
        folds = _splits(len(y), initial_train, horizon, step, gap, window)
        results = [
            _fit_spec(y[train], spec).forecast(
                horizon + gap, level=95.0 if level is None else level
            )
            for train, _ in folds
        ]

        def collect(attr):
            return np.stack([getattr(f, attr)[gap:] for f in results])

        lo, hi = (None, None) if level is None else (collect("lower"), collect("upper"))
        if level is not None and not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError(
                "model has no intervals, wrap it with Bootstrap or Conformal"
            )
        return Backtest(y, folds, collect("mean"), lo, hi, level)
    history, count = _design(predictors, len(y), "predictors")
    spec = json.dumps(spec)
    ranges, forecast, lower, upper = _internal.backtest(
        y, spec, initial_train, horizon, step, gap, window, level, history, count
    )
    folds = [(slice(a, b), slice(c, d)) for a, b, c, d in ranges]
    shape = (len(folds), horizon)
    return Backtest(
        y,
        folds,
        forecast.reshape(shape),
        None if level is None else lower.reshape(shape),
        None if level is None else upper.reshape(shape),
        level,
    )


__all__ = [
    "Backtest",
    "BacktestFold",
    "Fit",
    "Model",
    "arima_forecast",
    "backtest",
    "croston_forecast",
    "drift_forecast",
    "expanding_window_split",
    "fit",
    "forecast",
    "historic_average_forecast",
    "holt_winters_forecast",
    "naive_forecast",
    "sliding_window_split",
    "stl_forecast",
    "theta_forecast",
]

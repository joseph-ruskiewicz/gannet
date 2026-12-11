"""Polars expressions backed by gannet.

Each function returns a :class:`polars.Expr`, so it works in ``select``,
``with_columns``, ``group_by(...).agg(...)``, ``.over(...)``, and lazy
queries. Grouped queries fit one model per group, in parallel.

Time order
----------
Pass ``by`` to name a date or datetime column. Rows are put in time
order before fitting. Pass ``every`` as well (``"1d"``, ``"1mo"``,
``"15m"``, in Polars interval syntax) to check the spacing: a duplicate
or missing timestamp raises an error. Forecasts need both, and label
each forecast row with its future timestamp.

Without ``by``, rows are taken in the order they arrive.

Shapes
------
- Forecasts return one struct per step ahead. Follow them with
  ``.explode(...)`` and ``.unnest(...)`` in ``group_by(...).agg(...)``.
- Transforms and decompositions return one value per input row, in the
  input's own order, so they fit ``.over(...)``.
- Tests, statistics, and metrics return one value per series: a number,
  a list, or a struct.

Nulls
-----
A null in a value column is an error. The exceptions are
:func:`forward_fill`, :func:`backward_fill`, and
:func:`linear_interpolate`, which exist to fill them. Rows a transform
has no value for (the first rows of a difference, the ends of a moving
average) come back null.

Install with ``pip install "gannet-ts[polars]"``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Union

import polars as pl
from polars.plugins import register_plugin_function

from gannet_ts import _spec
from gannet_ts._spec import Model, ModelLike

__all__ = [
    "Model",
    "acf",
    "adf",
    "arch_lm",
    "arima_forecast",
    "auto_arima_forecast",
    "backward_fill",
    "box_cox",
    "box_cox_lambda",
    "canova_hansen",
    "catch22",
    "catch24",
    "ccf",
    "center",
    "coverage",
    "croston_forecast",
    "deseasonalize",
    "detect_period",
    "detrend",
    "difference",
    "drift_forecast",
    "engle_granger",
    "ewma",
    "find_periods",
    "forecast",
    "forward_fill",
    "friedman_test",
    "granger_causality",
    "historic_average_forecast",
    "holt_winters_forecast",
    "inv_box_cox",
    "inv_yeo_johnson",
    "jarque_bera",
    "kpss",
    "kruskal_wallis_test",
    "lag_regression",
    "lag_regression_forecast",
    "lasso",
    "lilliefors",
    "linear_interpolate",
    "linear_regression",
    "ljung_box",
    "loess",
    "mae",
    "mape",
    "mase",
    "min_max_scale",
    "mse",
    "mstl",
    "naive_forecast",
    "ndiffs",
    "nsdiffs",
    "ocsb",
    "pacf",
    "phillips_perron",
    "pinball_loss",
    "qs_test",
    "quantile_transform",
    "r2_score",
    "ridge",
    "rmse",
    "rmsse",
    "robust_scale",
    "seasonal_decompose",
    "seasonal_difference",
    "seasonal_naive_forecast",
    "seasonal_strength",
    "shapiro_wilk",
    "sma",
    "smape",
    "standardize",
    "stl",
    "stl_forecast",
    "theta_forecast",
    "winkler_score",
    "yeo_johnson",
    "yeo_johnson_lambda",
    "zivot_andrews",
]

_LIB = Path(__file__).parent

IntoExpr = Union[str, pl.Expr]


def _expr(column: IntoExpr) -> pl.Expr:
    return pl.col(column) if isinstance(column, str) else column


def _args(value: IntoExpr, by: IntoExpr | None, every: str | None) -> list[pl.Expr]:
    if every is not None and by is None:
        raise ValueError("`every` needs `by`, the date column it describes")
    return [_expr(value)] if by is None else [_expr(value), _expr(by)]


def _forecast(
    name: str,
    value: IntoExpr,
    by: IntoExpr | None,
    every: str | None,
    period: int,
    steps: int,
    level: float,
    lag: _spec.Spec | None = None,
    model: _spec.Spec | None = None,
) -> pl.Expr:
    if by is not None and every is None:
        raise ValueError("a forecast with `by` also needs `every`, to date the forecast rows")
    return register_plugin_function(
        plugin_path=_LIB,
        function_name=name,
        args=_args(value, by, every),
        kwargs={
            "every": every,
            "index": None if by is None else _expr(by).meta.output_name(),
            "period": period,
            "steps": steps,
            "level": level,
            "lag": lag,
            "model": model,
        },
        changes_length=True,
    )


def auto_arima_forecast(
    value: IntoExpr,
    *,
    steps: int,
    period: int = 0,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Pick an ARIMA model by stepwise search and forecast ``steps`` ahead.

    Returns ``steps`` rows of a struct with ``mean``, ``lower``, and
    ``upper``, led by the future timestamp (named after ``by``) or, with
    no ``by``, a ``step`` counter. In ``group_by(...).agg(...)`` follow
    it with ``.explode(...)`` and ``.unnest(...)``.
    """
    return _forecast("auto_arima_forecast", value, by, every, period, steps, level)


def seasonal_naive_forecast(
    value: IntoExpr,
    *,
    steps: int,
    period: int,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Forecast by repeating the last season. Same output as
    :func:`auto_arima_forecast`."""
    return _forecast("seasonal_naive_forecast", value, by, every, period, steps, level)


def lag_regression_forecast(
    value: IntoExpr,
    *,
    steps: int,
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Regress each series on its own lags and forecast ``steps`` ahead.

    The options are those of :func:`gannet_ts.lag_regression_forecast`,
    without outside regressors. Same output as
    :func:`auto_arima_forecast`.
    """
    lag = _spec.lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    return _forecast("lag_regression_forecast", value, by, every, 0, steps, level, lag)


def stl(
    value: IntoExpr,
    *,
    period: int,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """STL decomposition. Returns one struct per input row with
    ``trend``, ``seasonal``, and ``residual``, aligned to the rows as
    given. Use ``.over(...)`` to decompose each group in place."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="stl",
        args=_args(value, by, every),
        kwargs={"every": every, "period": period},
    )


def adf(
    value: IntoExpr,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Augmented Dickey-Fuller test. Returns one struct with
    ``statistic``, ``p_value``, ``lags_used``, and ``reject_unit_root``."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="adf",
        args=_args(value, by, every),
        kwargs={"every": every},
        returns_scalar=True,
    )


def detect_period(
    value: IntoExpr,
    *,
    max_period: int | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Find the seasonal period from peaks in the autocorrelation.
    Returns one integer, or null when the series shows no repeating
    pattern. ``max_period`` caps the search."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="detect_period",
        args=_args(value, by, every),
        kwargs={"every": every, "max_period": max_period},
        returns_scalar=True,
    )


def ocsb(
    value: IntoExpr,
    *,
    period: int,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """OCSB test for a seasonal unit root. Returns one struct with
    ``statistic``, ``critical_5pct``, ``lags_used``, and
    ``seasonal_unit_root`` (true means take a seasonal difference)."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="ocsb",
        args=_args(value, by, every),
        kwargs={"every": every, "period": period},
        returns_scalar=True,
    )


def _regression(
    target: IntoExpr,
    regressors: tuple[IntoExpr, ...],
    method: str,
    alpha: float,
    fit_intercept: bool,
) -> pl.Expr:
    if not regressors:
        raise ValueError("give at least one regressor column")
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="regression",
        args=[_expr(target), *(_expr(x) for x in regressors)],
        kwargs={"method": method, "penalty": float(alpha), "fit_intercept": fit_intercept},
        returns_scalar=True,
    )


def linear_regression(target: IntoExpr, *regressors: IntoExpr, fit_intercept: bool = True) -> pl.Expr:
    """Ordinary least squares of ``target`` on the regressor columns.

    Returns one struct with ``intercept``, ``coefficients``,
    ``std_errors``, ``p_values`` (lists, one entry per regressor in the
    order given), ``r_squared``, ``sigma2``, and ``df_residual``. In
    ``group_by(...).agg(...)`` it fits one regression per group.
    """
    return _regression(target, regressors, "ols", 0.0, fit_intercept)


def ridge(target: IntoExpr, *regressors: IntoExpr, alpha: float, fit_intercept: bool = True) -> pl.Expr:
    """Ridge regression. Same output as :func:`linear_regression`, with
    ``std_errors`` and ``p_values`` all NaN."""
    return _regression(target, regressors, "ridge", alpha, fit_intercept)


def lasso(target: IntoExpr, *regressors: IntoExpr, alpha: float, fit_intercept: bool = True) -> pl.Expr:
    """Lasso regression, which sets weak coefficients to exactly zero.
    Same output as :func:`ridge`."""
    return _regression(target, regressors, "lasso", alpha, fit_intercept)


def lag_regression(
    value: IntoExpr,
    *,
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Regress each series on its own lags and return the fitted model.

    Returns one struct with ``intercept``, ``terms`` (a name per
    coefficient, such as ``lag_1`` or ``season_3``), ``coefficients``,
    ``r_squared``, ``sigma2``, and ``df_residual``. The options are
    those of :func:`gannet_ts.lag_regression`, without outside
    regressors. For forecasts use :func:`lag_regression_forecast`.
    """
    lag = _spec.lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="lag_regression",
        args=_args(value, by, every),
        kwargs={"every": every, "lag": lag},
        returns_scalar=True,
    )


# ---- forecasts from any model ----------------------------------------------


def forecast(
    value: IntoExpr,
    model: ModelLike,
    /,
    *,
    steps: int,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
    **params: Any,
) -> pl.Expr:
    """Fit ``model`` to each series and forecast ``steps`` ahead.

    ``model`` is a name with its settings as keyword arguments, or a
    :class:`Model`, as in :func:`gannet_ts.forecast`::

        gp.forecast("sales", "theta", steps=12, period=12, by="month", every="1mo")

    Same output as :func:`auto_arima_forecast`. Croston has no
    prediction interval, so its struct has no ``lower`` and ``upper``.
    """
    spec = _spec.model_spec(model, params)
    return _forecast("forecast", value, by, every, 0, steps, level, model=spec)


def arima_forecast(
    value: IntoExpr,
    *,
    steps: int,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None = None,
    include_constant: bool = True,
    method: str = "css",
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Fit an ARIMA model of a given order and forecast ``steps``
    ahead. ``order`` is ``(p, d, q)`` and ``seasonal_order`` is ``(P,
    D, Q, period)``. See :func:`gannet_ts.arima_forecast`."""
    return forecast(
        value, "arima", steps=steps, by=by, every=every, level=level,
        order=order, seasonal_order=seasonal_order,
        include_constant=include_constant, method=method,
    )


def holt_winters_forecast(
    value: IntoExpr,
    *,
    steps: int,
    period: int = 0,
    trend: bool = True,
    damped: bool = False,
    seasonal: str = "additive",
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    phi: float | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Exponential smoothing with estimated weights: Holt-Winters with
    a ``period``, Holt's linear method without. See
    :func:`gannet_ts.holt_winters_forecast`."""
    return forecast(
        value, "holt_winters", steps=steps, by=by, every=every, level=level,
        period=period, trend=trend, damped=damped, seasonal=seasonal,
        alpha=alpha, beta=beta, gamma=gamma, phi=phi,
    )


def theta_forecast(
    value: IntoExpr,
    *,
    steps: int,
    period: int = 0,
    theta: float = 2.0,
    alpha: float | None = None,
    dynamic: bool = False,
    seasonal: str = "multiplicative",
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """The Theta method, or its dynamic form with ``dynamic=True``. See
    :func:`gannet_ts.theta_forecast`."""
    return forecast(
        value, "theta", steps=steps, by=by, every=every, level=level,
        period=period, theta=theta, alpha=alpha, dynamic=dynamic, seasonal=seasonal,
    )


def naive_forecast(
    value: IntoExpr,
    *,
    steps: int,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Forecast every step as the last observed value."""
    return forecast(value, "naive", steps=steps, by=by, every=every, level=level)


def drift_forecast(
    value: IntoExpr,
    *,
    steps: int,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Extend the straight line from the first value to the last."""
    return forecast(value, "drift", steps=steps, by=by, every=every, level=level)


def historic_average_forecast(
    value: IntoExpr,
    *,
    steps: int,
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Forecast every step as the mean of the series."""
    return forecast(value, "historic_average", steps=steps, by=by, every=every, level=level)


def stl_forecast(
    value: IntoExpr,
    *,
    steps: int,
    period: int,
    model: ModelLike = "auto_arima",
    robust: bool = False,
    seasonal: str = "additive",
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
    **params: Any,
) -> pl.Expr:
    """Remove the seasonal part with STL, forecast the rest with
    ``model``, and put the last seasonal cycle back. Extra keyword
    arguments are the inner model's settings. See
    :func:`gannet_ts.stl_forecast`."""
    return forecast(
        value, "stl", steps=steps, by=by, every=every, level=level,
        period=period, model=model, robust=robust, seasonal=seasonal, **params,
    )


def croston_forecast(
    value: IntoExpr,
    *,
    steps: int,
    variant: str = "classic",
    alpha: float = 0.1,
    interval_alpha: float | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Croston's method for intermittent demand. Returns ``steps`` rows
    of a struct with the future timestamp (or ``step``) and ``mean``,
    the demand rate per period. There is no interval. See
    :func:`gannet_ts.croston_forecast`."""
    return forecast(
        value, "croston", steps=steps, by=by, every=every,
        variant=variant, alpha=alpha, interval_alpha=interval_alpha,
    )


# ---- transforms ------------------------------------------------------------


def _transform(
    value: IntoExpr, spec: _spec.Spec, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="transform",
        args=_args(value, by, every),
        kwargs={"every": every, "spec": spec},
    )


def center(value: IntoExpr) -> pl.Expr:
    """Subtract the mean."""
    return _transform(value, _spec.transform("center"))


def standardize(value: IntoExpr) -> pl.Expr:
    """Subtract the mean and divide by the sample standard deviation."""
    return _transform(value, _spec.transform("standardize"))


def min_max_scale(value: IntoExpr) -> pl.Expr:
    """Rescale to ``[0, 1]``."""
    return _transform(value, _spec.transform("min_max_scale"))


def robust_scale(value: IntoExpr) -> pl.Expr:
    """Subtract the median and divide by the interquartile range."""
    return _transform(value, _spec.transform("robust_scale"))


def quantile_transform(value: IntoExpr, *, output: str = "uniform") -> pl.Expr:
    """Map each series onto a uniform or a normal distribution by its
    own quantiles."""
    return _transform(value, _spec.transform("quantile_transform", output=output))


def box_cox(
    value: IntoExpr,
    lmbda: float | str = "mle",
    *,
    period: int = 0,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Box-Cox transform. ``lmbda`` is a number or an estimator
    (``"mle"``, ``"pearsonr"``, ``"guerrero"`` with ``period``), fitted
    per group. :func:`box_cox_lambda` returns the estimate itself."""
    return _transform(value, _spec.power("box_cox", lmbda, period), by, every)


def inv_box_cox(value: IntoExpr, lmbda: float) -> pl.Expr:
    """Undo :func:`box_cox` for a given ``lmbda``."""
    return _transform(value, _spec.power("inv_box_cox", float(lmbda)))


def yeo_johnson(value: IntoExpr, lmbda: float | str = "mle") -> pl.Expr:
    """Yeo-Johnson transform. ``lmbda`` is a number, ``"mle"``, or
    ``"pearsonr"``."""
    return _transform(value, _spec.power("yeo_johnson", lmbda))


def inv_yeo_johnson(value: IntoExpr, lmbda: float) -> pl.Expr:
    """Undo :func:`yeo_johnson` for a given ``lmbda``."""
    return _transform(value, _spec.power("inv_yeo_johnson", float(lmbda)))


def difference(
    value: IntoExpr, d: int = 1, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Difference ``d`` times. The output keeps the input's length: the
    first ``d`` rows in time, which have no difference, are null."""
    return _transform(value, _spec.transform("difference", d=int(d)), by, every)


def seasonal_difference(
    value: IntoExpr,
    period: int,
    d: int = 1,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Seasonally difference ``d`` times at lag ``period``. The first
    ``d * period`` rows in time are null."""
    spec = _spec.transform("seasonal_difference", period=int(period), d=int(d))
    return _transform(value, spec, by, every)


def forward_fill(
    value: IntoExpr, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Fill each null or NaN with the last value before it in time.
    Rows with nothing before them stay as they were."""
    return _transform(value, _spec.transform("forward_fill"), by, every)


def backward_fill(
    value: IntoExpr, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Fill each null or NaN with the next value after it in time. Rows
    with nothing after them stay as they were."""
    return _transform(value, _spec.transform("backward_fill"), by, every)


def linear_interpolate(
    value: IntoExpr, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Fill each run of nulls or NaNs with a straight line between its
    neighbours. A gap at either end takes the nearest value."""
    return _transform(value, _spec.transform("linear_interpolate"), by, every)


def sma(
    value: IntoExpr, window: int, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Centred moving average. The first and last ``window // 2`` rows
    in time are null."""
    return _transform(value, _spec.transform("sma", window=int(window)), by, every)


def ewma(
    value: IntoExpr,
    alpha: float | None = None,
    *,
    span: float | None = None,
    half_life: float | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Exponentially weighted moving average. Give one of ``alpha``,
    ``span``, or ``half_life``."""
    return _transform(value, _spec.ewma(alpha, span, half_life), by, every)


def loess(
    value: IntoExpr,
    span: float,
    *,
    degree: int = 1,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """LOESS smoother. ``span`` is the fraction of the points in each
    local fit."""
    spec = _spec.transform("loess", span=float(span), degree=int(degree))
    return _transform(value, spec, by, every)


def detrend(
    value: IntoExpr, degree: int = 1, *, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Subtract a least-squares polynomial trend."""
    return _transform(value, _spec.transform("detrend", degree=int(degree)), by, every)


def deseasonalize(
    value: IntoExpr,
    period: int,
    *,
    mode: str = "additive",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Remove the seasonal pattern that classical decomposition finds."""
    spec = _spec.transform("deseasonalize", period=int(period), mode=mode)
    return _transform(value, spec, by, every)


# ---- decompositions --------------------------------------------------------


def seasonal_decompose(
    value: IntoExpr,
    *,
    period: int,
    mode: str = "additive",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Classical decomposition by moving averages. Same output as
    :func:`stl`, except that ``trend`` and ``residual`` are null for
    the first and last ``period // 2`` rows in time."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="seasonal_decompose",
        args=_args(value, by, every),
        kwargs={"every": every, "period": period, "mode": mode},
    )


def mstl(
    value: IntoExpr,
    *,
    periods: Iterable[int],
    windows: Iterable[int] | None = None,
    iterations: int = 2,
    robust: bool = False,
    mode: str = "additive",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """MSTL decomposition for several seasonal periods. Returns one
    struct per input row with ``trend``, a ``seasonal_<period>`` field
    for each period (ascending), and ``residual``."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="mstl",
        args=_args(value, by, every),
        kwargs={"every": every, "spec": _spec.mstl(periods, windows, iterations, robust, mode)},
    )


# ---- statistics and tests --------------------------------------------------


def _test(
    values: list[IntoExpr],
    spec: _spec.Spec,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    if every is not None and by is None:
        raise ValueError("`every` needs `by`, the date column it describes")
    args = [_expr(v) for v in values]
    if by is not None:
        args.append(_expr(by))
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="run_test",
        args=args,
        kwargs={"every": every, "spec": spec},
        returns_scalar=True,
    )


def acf(
    value: IntoExpr,
    nlags: int | None = None,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Autocorrelation at lags ``0..nlags``, as one list."""
    return _test([value], _spec.test("acf", lags=nlags), by, every)


def pacf(
    value: IntoExpr,
    nlags: int | None = None,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Partial autocorrelation at lags ``0..nlags``, as one list."""
    return _test([value], _spec.test("pacf", lags=nlags), by, every)


def ccf(
    x: IntoExpr,
    y: IntoExpr,
    nlags: int | None = None,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Cross-correlation of ``x[t + k]`` with ``y[t]`` at lags
    ``0..nlags``, as one list."""
    return _test([x, y], _spec.test("ccf", lags=nlags), by, every)


def kpss(
    value: IntoExpr,
    *,
    regression: str = "c",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """KPSS stationarity test. Returns one struct with ``statistic``,
    ``p_value``, ``lags_used``, ``critical_5pct``, and
    ``reject_stationarity``."""
    return _test([value], _spec.test("kpss", regression=regression), by, every)


def phillips_perron(
    value: IntoExpr,
    *,
    regression: str = "c",
    lags: int | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Phillips-Perron unit-root test. Returns one struct with
    ``statistic``, ``p_value``, ``lags_used``, ``n_obs``,
    ``critical_1pct``, ``critical_5pct``, ``critical_10pct``, and
    ``reject_unit_root``."""
    spec = _spec.test("phillips_perron", regression=regression, lags=lags)
    return _test([value], spec, by, every)


def zivot_andrews(
    value: IntoExpr,
    *,
    regression: str = "c",
    trim: float = 0.15,
    max_lag: int | None = None,
    lag_selection: str = "aic",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Zivot-Andrews unit-root test with one structural break. Returns
    one struct with ``statistic``, ``p_value``, ``lags_used``,
    ``break_index`` (counted in time order), the three critical values,
    and ``reject_unit_root``."""
    spec = _spec.test(
        "zivot_andrews",
        regression=regression,
        trim=float(trim),
        max_lag=max_lag,
        lag_selection=lag_selection,
    )
    return _test([value], spec, by, every)


def ndiffs(
    value: IntoExpr, *, max_d: int = 2, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """How many times to difference each series, as one integer."""
    return _test([value], _spec.test("ndiffs", max_d=int(max_d)), by, every)


def nsdiffs(
    value: IntoExpr,
    *,
    period: int,
    max_d: int = 1,
    test: str = "strength",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """How many seasonal differences each series needs, as one integer.
    ``test`` is ``"strength"``, ``"ocsb"``, or ``"ch"``."""
    spec = _spec.test("nsdiffs", period=int(period), max_d=int(max_d), method=test)
    return _test([value], spec, by, every)


def ljung_box(
    value: IntoExpr,
    *,
    lags: int,
    fitted_params: int = 0,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Ljung-Box test for autocorrelation. Returns one struct with
    ``statistic``, ``p_value``, and ``df``."""
    spec = _spec.test("ljung_box", lags=int(lags), fitted_params=int(fitted_params))
    return _test([value], spec, by, every)


def jarque_bera(value: IntoExpr) -> pl.Expr:
    """Jarque-Bera normality test. Returns one struct with
    ``statistic``, ``p_value``, and ``reject_normality``."""
    return _test([value], _spec.test("jarque_bera"))


def shapiro_wilk(value: IntoExpr) -> pl.Expr:
    """Shapiro-Wilk normality test. Same output as :func:`jarque_bera`."""
    return _test([value], _spec.test("shapiro_wilk"))


def lilliefors(value: IntoExpr) -> pl.Expr:
    """Lilliefors normality test. Same output as :func:`jarque_bera`."""
    return _test([value], _spec.test("lilliefors"))


def arch_lm(
    value: IntoExpr,
    *,
    lags: int | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Engle's ARCH-LM test. Returns one struct with ``statistic``,
    ``p_value``, ``df``, and ``reject_homoskedasticity``."""
    return _test([value], _spec.test("arch_lm", lags=lags), by, every)


def seasonal_strength(
    value: IntoExpr, *, period: int, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """The share of detrended variance the seasonal pattern explains,
    as one number from 0 to 1."""
    return _test([value], _spec.test("seasonal_strength", period=int(period)), by, every)


def qs_test(
    value: IntoExpr, *, period: int, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """QS seasonality test. Returns one struct with ``statistic``,
    ``p_value``, ``df``, and ``seasonal``."""
    return _test([value], _spec.test("qs_test", period=int(period)), by, every)


def friedman_test(
    value: IntoExpr, *, period: int, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Friedman seasonality test. Same output as :func:`qs_test`."""
    return _test([value], _spec.test("friedman_test", period=int(period)), by, every)


def kruskal_wallis_test(
    value: IntoExpr, *, period: int, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Kruskal-Wallis seasonality test. Same output as :func:`qs_test`."""
    return _test([value], _spec.test("kruskal_wallis_test", period=int(period)), by, every)


def canova_hansen(
    value: IntoExpr, *, period: int, by: IntoExpr | None = None, every: str | None = None
) -> pl.Expr:
    """Canova-Hansen test for a drifting seasonal pattern. Returns one
    struct with ``statistic``, ``critical_5pct``, and
    ``reject_stable_seasonality``."""
    return _test([value], _spec.test("canova_hansen", period=int(period)), by, every)


def find_periods(
    value: IntoExpr,
    *,
    max_period: int | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Every seasonal period the autocorrelation shows. Returns one
    struct with two lists, ``periods`` and ``acf``, strongest first.
    Both are empty when nothing repeats."""
    return _test([value], _spec.test("find_periods", max_period=max_period), by, every)


def granger_causality(
    y: IntoExpr,
    x: IntoExpr,
    *,
    lags: int,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Does the past of ``x`` help predict ``y``? Returns one struct
    with the fields of :class:`gannet_ts.GrangerResult`, ending in
    ``causes``."""
    return _test([y, x], _spec.test("granger_causality", lags=int(lags)), by, every)


def engle_granger(
    y: IntoExpr,
    *x: IntoExpr,
    trend: str = "c",
    max_lag: int | None = None,
    lag_selection: str = "aic",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Engle-Granger cointegration test of ``y`` against one to five
    other columns. Returns one struct with ``statistic``, ``p_value``,
    ``lags_used``, the three critical values, and ``cointegrated``."""
    if not x:
        raise ValueError("give at least one other column")
    spec = _spec.test(
        "engle_granger",
        regression=trend,
        max_lag=max_lag,
        lag_selection=lag_selection,
        n_series=len(x) + 1,
    )
    return _test([y, *x], spec, by, every)


def box_cox_lambda(
    value: IntoExpr,
    method: str = "mle",
    *,
    period: int = 0,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """The Box-Cox lambda that ``method`` estimates, as one number."""
    spec = _spec.test("box_cox_lambda", method=method, period=int(period))
    return _test([value], spec, by, every)


def yeo_johnson_lambda(value: IntoExpr, method: str = "mle") -> pl.Expr:
    """The Yeo-Johnson lambda that ``method`` estimates, as one number."""
    return _test([value], _spec.test("yeo_johnson_lambda", method=method))


def catch22(
    value: IntoExpr,
    *,
    short_names: bool = False,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """The catch22 features. Returns one struct with a field per
    feature. In ``group_by(...).agg(...)`` follow it with
    ``.unnest(...)`` for one row of features per group."""
    return _test([value], _spec.test("catch22", short_names=bool(short_names)), by, every)


def catch24(
    value: IntoExpr,
    *,
    short_names: bool = False,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """catch22 plus the mean and the standard deviation."""
    return _test([value], _spec.test("catch24", short_names=bool(short_names)), by, every)


# ---- metrics ---------------------------------------------------------------


def _metric(columns: list[IntoExpr], spec: _spec.Spec) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="metric",
        args=[_expr(c) for c in columns],
        kwargs={"spec": spec},
        returns_scalar=True,
    )


def mae(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """Mean absolute error, as one number."""
    return _metric([actual, forecast], _spec.metric("mae"))


def mse(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """Mean squared error."""
    return _metric([actual, forecast], _spec.metric("mse"))


def rmse(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """Root mean squared error."""
    return _metric([actual, forecast], _spec.metric("rmse"))


def mape(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """Mean absolute percentage error, in percent."""
    return _metric([actual, forecast], _spec.metric("mape"))


def smape(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """Symmetric mean absolute percentage error, in percent."""
    return _metric([actual, forecast], _spec.metric("smape"))


def r2_score(actual: IntoExpr, forecast: IntoExpr) -> pl.Expr:
    """The share of variance explained."""
    return _metric([actual, forecast], _spec.metric("r2_score"))


def pinball_loss(actual: IntoExpr, forecast: IntoExpr, q: float) -> pl.Expr:
    """Pinball loss of a forecast of the ``q`` quantile."""
    return _metric([actual, forecast], _spec.metric("pinball_loss", q=q))


def mase(actual: IntoExpr, forecast: IntoExpr, train: IntoExpr, *, period: int = 1) -> pl.Expr:
    """Mean absolute scaled error. ``train`` is the training series in
    time order. It can be a different length from the other two, for
    example ``pl.col("y").filter(pl.col("is_train"))``."""
    return _metric([actual, forecast, train], _spec.metric("mase", period=period))


def rmsse(actual: IntoExpr, forecast: IntoExpr, train: IntoExpr, *, period: int = 1) -> pl.Expr:
    """Root mean squared scaled error. Takes ``train`` as :func:`mase`
    does."""
    return _metric([actual, forecast, train], _spec.metric("rmsse", period=period))


def coverage(actual: IntoExpr, lower: IntoExpr, upper: IntoExpr) -> pl.Expr:
    """The share of rows whose ``actual`` lies inside ``[lower,
    upper]``, from 0 to 1."""
    return _metric([actual, lower, upper], _spec.metric("coverage"))


def winkler_score(
    actual: IntoExpr, lower: IntoExpr, upper: IntoExpr, *, level: float = 95.0
) -> pl.Expr:
    """Winkler score of a prediction interval built for ``level``
    percent coverage."""
    return _metric([actual, lower, upper], _spec.metric("winkler_score", level=level))

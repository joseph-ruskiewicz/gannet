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

Install with ``pip install "gannet-ts[polars]"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import polars as pl
from polars.plugins import register_plugin_function

__all__ = [
    "adf",
    "auto_arima_forecast",
    "detect_period",
    "lag_regression",
    "lag_regression_forecast",
    "lasso",
    "linear_regression",
    "ocsb",
    "ridge",
    "seasonal_naive_forecast",
    "stl",
]

_LIB = Path(__file__).parent

IntoExpr = Union[str, pl.Expr]


def _expr(column: IntoExpr) -> pl.Expr:
    return pl.col(column) if isinstance(column, str) else column


def _args(value: IntoExpr, by: IntoExpr | None, every: str | None) -> list[pl.Expr]:
    if every is not None and by is None:
        raise ValueError("`every` needs `by`, the date column it describes")
    return [_expr(value)] if by is None else [_expr(value), _expr(by)]


def _forecast(name, value, by, every, period, steps, level, lag=None) -> pl.Expr:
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
    lags,
    rolling_means=(),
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
    from gannet_ts import _lag_terms

    lag = _lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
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


def _regression(target, regressors, method, alpha, fit_intercept) -> pl.Expr:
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
    lags,
    rolling_means=(),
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
    from gannet_ts import _lag_terms

    lag = _lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="lag_regression",
        args=_args(value, by, every),
        kwargs={"every": every, "lag": lag},
        returns_scalar=True,
    )

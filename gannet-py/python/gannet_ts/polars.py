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
    "ocsb",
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


def _forecast(name, value, by, every, period, steps, level) -> pl.Expr:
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

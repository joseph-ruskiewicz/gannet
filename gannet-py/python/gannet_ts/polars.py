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

Clustering
----------
:func:`kmeans`, :func:`kshape`, and :func:`kmedoids` read a column that
holds one whole series per row, as a ``List`` or ``Array`` of numbers,
and return a cluster label for each row. :func:`dtw`, :func:`soft_dtw`,
and :func:`sbd` compare the series in two such columns row by row.

Install with ``pip install "gannet-ts[polars]"``.

    import gannet_ts.polars as gp

    df = gp.datasets.air_passengers()
    result = df.select(gp.sma("y", 12).alias("moving_average"))
"""

from __future__ import annotations

import json
import sys

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Union

import polars as pl
from polars.plugins import register_plugin_function

from gannet_ts import DtwKnn, DtwKnnRegressor, _spec
from gannet_ts.datasets import polars as datasets
from gannet_ts._spec import Model, ModelLike
from gannet_ts._workflows import Conformal, Ensemble, GridSearch, ModelSearch, Pipeline

# Both dotted import paths refer to the same loaders.
sys.modules[__name__ + ".datasets"] = datasets

__all__ = [
    "datasets",
    "lag_matrix", "catch22_batch",
    "regression_fitted",
    "regression_residuals",
    "arima_ljung_box",
    "expanding_window_split",
    "sliding_window_split",
    "lag_backtest_mae",
    "euclidean",
    "lb_keogh",
    "soft_dtw_divergence",
    "dtw_path",
    "sbd_with_shift",
    "pairwise_distances",
    "cross_distances",
    "euclidean_barycenter",
    "shape_extraction",
    "dba",
    "soft_dtw_barycenter",
    "kmeans_predict",
    "kmedoids_precomputed",
    "silhouette_samples",
    "silhouette_score",
    "adjusted_rand_index",

    "mean",
    "median",
    "variance",
    "std_dev",
    "skewness",
    "kurtosis",
    "quantile",
    "quantiles",
    "loess_at",
    "catch_feature",
    "dn_histogram_mode",
    "welch_centroid",
    "rolling_sum",
    "rolling_mean",
    "rolling_min",
    "rolling_max",
    "rolling_median",
    "rolling_std",
    "rolling_var",
    "rolling_quantile",
    "rfft",
    "irfft",
    "rfftfreq",

    "DtwKnn",
    "DtwKnnRegressor",
    "dtw_knn_regression",
    "anomaly_scores",
    "detect_anomalies",
    "change_points",
    "dtw_knn",
    "auto_ets_forecast",
    "direct_forecast",
    "multi_output_forecast",
    "Conformal",
    "Ensemble",
    "GridSearch",
    "ModelSearch",
    "Pipeline",
    "compare_models",
    "grid_search",
    "Model",
    "acf",
    "acf_confint",
    "acovf",
    "adf",
    "arch_lm",
    "arima_forecast",
    "auto_arima_forecast",
    "backtest",
    "backward_fill",
    "box_cox",
    "box_cox_lambda",
    "breusch_pagan",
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
    "dtw",
    "engle_granger",
    "ewma",
    "find_periods",
    "fit",
    "fitted",
    "residuals",
    "forecast",
    "forward_fill",
    "fourier_terms",
    "friedman_test",
    "granger_causality",
    "historic_average_forecast",
    "holt_winters_forecast",
    "inv_box_cox",
    "inv_yeo_johnson",
    "inverse_transform",
    "jarque_bera",
    "johansen",
    "kmeans",
    "kmedoids",
    "kolmogorov_smirnov",
    "kpss",
    "kruskal_wallis_test",
    "kshape",
    "lag_regression",
    "lag_regression_forecast",
    "lasso",
    "lilliefors",
    "linear_interpolate",
    "linear_regression",
    "linear_trend",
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
    "periodogram",
    "phillips_perron",
    "pinball_loss",
    "qs_test",
    "quantile_transform",
    "r2_score",
    "ridge",
    "rmse",
    "rmsse",
    "robust_scale",
    "sbd",
    "seasonal_decompose",
    "seasonal_difference",
    "seasonal_dummies",
    "seasonal_naive_forecast",
    "seasonal_strength",
    "shapiro_wilk",
    "sma",
    "smape",
    "soft_dtw",
    "standardize",
    "stl",
    "stl_forecast",
    "theta_forecast",
    "welch",
    "white",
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
    predictors: tuple[str, ...] = (),
    future_predictors: list[list[float]] | None = None,
    schedules: tuple[pl.Expr, ...] = (),
) -> pl.Expr:
    if by is not None and every is None:
        raise ValueError("a forecast with `by` also needs `every`, to date the forecast rows")
    args = _args(value, by, every)
    args.extend(schedules)
    if predictors:
        args[1:1] = [pl.col(column) for column in predictors]
    return register_plugin_function(
        plugin_path=_LIB,
        function_name=name,
        args=args,
        kwargs={
            "every": every,
            "index": None if by is None else _expr(by).meta.output_name(),
            "period": period,
            "steps": steps,
            "level": level,
            "lag": lag,
            "model": model,
            "future_predictors": future_predictors or [],
            "schedules": len(schedules),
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
    max_p: int | None = None,
    max_d: int | None = None,
    max_q: int | None = None,
    max_seasonal_p: int | None = None,
    max_seasonal_d: int | None = None,
    max_seasonal_q: int | None = None,
    method: str = "css",
    include_constant: bool | None = None,
    max_iter: int | None = None,
) -> pl.Expr:
    """Pick an ARIMA model by stepwise search and forecast ``steps`` ahead.

    Returns ``steps`` rows of a struct with ``mean``, ``lower``, and
    ``upper``, led by the future timestamp (named after ``by``) or, with
    no ``by``, a ``step`` counter. In ``group_by(...).agg(...)`` follow
    it with ``.explode(...)`` and ``.unnest(...)``.
    """
    return _forecast(
        "auto_arima_forecast",
        value,
        by,
        every,
        period,
        steps,
        level,
        model=_spec._auto_arima(
            period=period,
            max_p=max_p,
            max_d=max_d,
            max_q=max_q,
            max_seasonal_p=max_seasonal_p,
            max_seasonal_d=max_seasonal_d,
            max_seasonal_q=max_seasonal_q,
            method=method,
            include_constant=include_constant,
            max_iter=max_iter,
        ),
    )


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
    predictors: Iterable[str] | None = None,
    future_predictors: pl.DataFrame | None = None,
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
    with optional outside regressors in historical and future column order. Same output as
    :func:`auto_arima_forecast`.
    """
    lag = _spec.lag_terms(
        lags,
        rolling_means,
        trend,
        seasonal_dummies,
        fourier,
        ridge,
        lasso,
        fit_intercept,
    )
    if (predictors is None) != (future_predictors is None):
        raise ValueError("predictors and future_predictors go together")
    names = (predictors,) if isinstance(predictors, str) else tuple(predictors or ())
    future = []
    if future_predictors is not None:
        if (
            not names
            or len(set(names)) != len(names)
            or future_predictors.height != steps
        ):
            raise ValueError("expected distinct predictors and a future row per step")
        for name in names:
            column = future_predictors[name].cast(pl.Float64)
            if column.null_count() or not column.is_finite().all():
                raise ValueError("future predictors must be finite")
            future.append(column.to_list())
    return _forecast(
        "lag_regression_forecast",
        value,
        by,
        every,
        0,
        steps,
        level,
        lag,
        predictors=names,
        future_predictors=future,
    )


def stl(
    value: IntoExpr,
    *,
    period: int,
    seasonal_window: int | str | None = None,
    trend_window: int | None = None,
    inner_iters: int | None = None,
    outer_iters: int | None = None,
    mode: str = "additive",
    seasonal_jump: int | None = None,
    trend_jump: int | None = None,
    low_pass_jump: int | None = None,
    missing: str = "error",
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
        kwargs={
            "options": _spec.stl_settings(
                seasonal_window=seasonal_window,
                trend_window=trend_window,
                inner_iters=inner_iters,
                outer_iters=outer_iters,
                mode=mode,
                seasonal_jump=seasonal_jump,
                trend_jump=trend_jump,
                low_pass_jump=low_pass_jump,
                missing=missing,
            ),
            "every": every,
            "period": period,
        },
    )


def adf(
    value: IntoExpr,
    *,
    regression: str = "c",
    max_lag: int | None = None,
    lag_selection: str = "aic",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Augmented Dickey-Fuller test. Returns one struct with
    ``statistic``, ``p_value``, ``lags_used``, and ``reject_unit_root``."""
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="adf",
        args=_args(value, by, every),
        kwargs={
            "options": dict(
                regression=regression, max_lag=max_lag, lag_selection=lag_selection
            ),
            "every": every,
        },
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
    spec = _spec.forecast_spec(model, params, steps)
    return _forecast("forecast", value, by, every, 0, steps, level, model=spec)


def _leaderboard(
    value: IntoExpr, search: ModelSearch, by: IntoExpr | None, every: str | None,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="leaderboard",
        args=_args(value, by, every),
        kwargs={
            "model": search.spec,
            "labels": [repr(m) for m in search.models],
            "metrics": list(search.metrics),
            "every": every,
        },
        changes_length=True,
    )


def compare_models(
    value: IntoExpr, models: Iterable[ModelLike], *, by: IntoExpr | None = None,
    every: str | None = None, **options: Any,
) -> pl.Expr:
    """One row per ranked candidate with its zero-based index, model and mean scores."""
    return _leaderboard(value, ModelSearch(models, **options), by, every)


def grid_search(
    value: IntoExpr, model: str, param_grid: Mapping[str, Iterable[Any]], *,
    by: IntoExpr | None = None, every: str | None = None, **options: Any,
) -> pl.Expr:
    """Rank grid configurations by rolling validation within each group."""
    return _leaderboard(value, GridSearch(model, param_grid, **options), by, every)


def _fit(
    function: str,
    value: IntoExpr,
    model: ModelLike,
    params: dict[str, Any],
    by: IntoExpr | None,
    every: str | None,
    scalar: bool,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name=function,
        args=_args(value, by, every),
        kwargs={"every": every, "model": _spec.model_spec(model, params)},
        returns_scalar=scalar,
    )


def fit(
    value: IntoExpr,
    model: ModelLike,
    /,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
    **params: Any,
) -> pl.Expr:
    """Fit ``model`` and return what it estimated, as one struct.

    The fields are those of :class:`gannet_ts.Fit`'s ``params`` for the
    model: for ``auto_arima``, the chosen ``order`` and
    ``seasonal_order``, the coefficients with their standard errors,
    and ``aicc``. In ``group_by(...).agg(...)`` follow it with
    ``.unnest(...)`` for one row per group::

        df.group_by("store").agg(
            fit=gp.fit("sales", "auto_arima", period=12)
        ).unnest("fit")
    """
    return _fit("model_fit", value, model, params, by, every, scalar=True)


def fitted(
    value: IntoExpr,
    model: ModelLike,
    /,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
    **params: Any,
) -> pl.Expr:
    """Fit ``model`` and return its one-step-ahead fitted values, one
    per input row. Use residuals() for model errors.

    Rows the model has no value for (the first row of ``naive``, the
    first season of ``seasonal_naive``) are null. An ARIMA repeats
    the observation over the rows its differencing uses up.
    """
    return _fit("model_fitted", value, model, params, by, every, scalar=False)


def residuals(
    value: IntoExpr,
    model: ModelLike,
    /,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
    **params: Any,
) -> pl.Expr:
    """Return the fitted model's residuals in input order."""
    return _fit("model_residuals", value, model, params, by, every, scalar=False)


def backtest(
    value: IntoExpr,
    model: ModelLike,
    /,
    *,
    horizon: int,
    initial_train: int,
    step: int | None = None,
    gap: int = 0,
    window: str = "expanding",
    level: float | None = None,
    predictors: Iterable[str] | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
    **params: Any,
) -> pl.Expr:
    """Refit ``model`` on each cross-validation fold and keep its
    forecasts beside what happened.

    The folds and the settings are those of :func:`gannet_ts.backtest`.
    For lag regression or fixed-order ARIMA, supply predictor column names.
    They follow the time ordering of ``value`` and must be known through
    the gap and test window at each cutoff.
    The result has one struct row per test observation, with fields
    ``fold`` (from 0), ``step`` (position in the test window, from 1),
    ``lead`` (steps from the training cutoff, equal to ``gap + step``),
    ``actual``, and ``forecast``.
    With ``by`` it also has the timestamp each row forecasts, under the
    ``by`` column's name, and with ``level`` it has ``lower`` and
    ``upper``. Score it with the metric expressions::

        bt = (
            df.group_by("store")
            .agg(bt=gp.backtest("sales", "theta", horizon=12, initial_train=60, period=12))
            .explode("bt")
            .unnest("bt")
        )
        bt.group_by("store", "fold").agg(gp.smape("actual", "forecast"))
    """
    names = (predictors,) if isinstance(predictors, str) else tuple(predictors or ())
    if predictors is not None and (not names or len(set(names)) != len(names)):
        raise ValueError("expected distinct predictor column names")
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="backtest",
        args=[*_args(value, by, every), *(pl.col(name) for name in names)],
        kwargs={
            "every": every,
            "index": None if by is None else _expr(by).meta.output_name(),
            "model": _spec.forecast_spec(model, params, horizon + gap),
            "horizon": int(horizon),
            "initial_train": int(initial_train),
            "step": None if step is None else int(step),
            "gap": int(gap),
            "window": window,
            "level": None if level is None else float(level),
        },
        changes_length=True,
    )


def arima_forecast(
    value: IntoExpr,
    *,
    steps: int,
    order: tuple[int, int, int],
    predictors: Iterable[str] | None = None,
    future_predictors: pl.DataFrame | None = None,
    group_by: str | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    include_constant: bool = True,
    method: str = "css",
    by: IntoExpr | None = None,
    every: str | None = None,
    level: float = 95.0,
) -> pl.Expr:
    """Fit an ARIMA model of a given order and forecast ``steps``
    ahead. ``order`` is ``(p, d, q)`` and ``seasonal_order`` is ``(P,
    D, Q, period)``. For ARIMAX, supply historical column names in
    ``predictors`` and the same columns in ``future_predictors``, one row
    per step in forecast order. Set ``group_by`` to the grouping column
    shared by history and future to use a separate schedule per group.
    Otherwise all groups share the same schedule.
    """
    if (predictors is None) != (future_predictors is None):
        raise ValueError("predictors and future_predictors go together")
    if group_by is not None and future_predictors is None:
        raise ValueError("group_by requires future_predictors")
    schedules: tuple[pl.Expr, ...] = ()
    names: tuple[str, ...] = ()
    future: list[list[float]] = []
    if predictors is not None and future_predictors is not None:
        names = (predictors,) if isinstance(predictors, str) else tuple(predictors)
        if not names or len(set(names)) != len(names):
            raise ValueError("predictors must contain distinct column names")
        if group_by is None and future_predictors.height != steps:
            raise ValueError("future_predictors must have one row per forecast step")
        for name in names:
            if name not in future_predictors:
                raise ValueError(f"future_predictors is missing {name!r}")
            values = future_predictors[name].cast(pl.Float64)
            if values.null_count() or not values.is_finite().all():
                raise ValueError(f"future_predictors column {name!r} must be finite")
            if group_by is None:
                future.append(values.to_list())
        if group_by is not None:
            if group_by not in future_predictors or group_by in names:
                raise ValueError("group_by must name a separate column in future_predictors")
            if future_predictors[group_by].null_count():
                raise ValueError("future_predictors group keys cannot be null")
            grouped = future_predictors.group_by(group_by).agg(pl.col(*names).cast(pl.Float64))
            if not grouped.height or (grouped[names[0]].list.len() != steps).any():
                raise ValueError("future_predictors must have exactly steps rows per group")
            # Resolve one list per key inside each Polars aggregation. A mixed
            # history yields more than one list and fails the horizon check.
            keys = pl.lit(grouped[group_by]).implode()
            schedules = tuple(
                pl.col(group_by).unique().replace_strict(
                    keys, pl.lit(grouped[name]).implode(),
                    default=pl.lit(None, dtype=pl.List(pl.Float64)),
                    return_dtype=pl.List(pl.Float64),
                ).explode()
                for name in names
            )
    spec = _spec.model_spec("arima", dict(
        order=order, seasonal_order=seasonal_order,
        include_constant=include_constant, method=method,
    ))
    return _forecast(
        "forecast", value, by, every, 0, steps, level, model=spec,
        predictors=names, future_predictors=future, schedules=schedules,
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
    value: IntoExpr,
    spec: _spec.Spec,
    by: IntoExpr | None = None,
    every: str | None = None,
    train: IntoExpr | None = None,
) -> pl.Expr:
    if train is not None:
        args = _args(value, by, every)
        return register_plugin_function(
            plugin_path=_LIB,
            function_name="fitted_transform",
            args=[args[0], _expr(train), *args[1:]],
            kwargs={"every": every, "spec": spec, "masked": True, "ordered": by is not None},
        )
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="transform",
        args=_args(value, by, every),
        kwargs={"every": every, "spec": spec},
    )


def center(value: IntoExpr) -> pl.Expr:
    """Subtract the mean."""
    return _transform(value, _spec.transform("center"))


def standardize(value: IntoExpr, *, train: IntoExpr | None = None) -> pl.Expr:
    """Subtract the mean and divide by the sample standard deviation.

    With ``train``, a boolean column, the mean and deviation come from
    the rows where it is true and every row is scaled by them, so test
    rows don't leak into the scaling::

        df.with_columns(z=gp.standardize("sales", train=pl.col("month") < cutoff))
    """
    return _transform(value, _spec.transform("standardize"), train=train)


def min_max_scale(value: IntoExpr, *, train: IntoExpr | None = None) -> pl.Expr:
    """Rescale to ``[0, 1]``. With ``train``, a boolean column, the
    range comes from the rows where it is true, and other rows can
    land outside ``[0, 1]``."""
    return _transform(value, _spec.transform("min_max_scale"), train=train)


def robust_scale(value: IntoExpr, *, train: IntoExpr | None = None) -> pl.Expr:
    """Subtract the median and divide by the interquartile range. With
    ``train``, a boolean column, both come from the rows where it is
    true."""
    return _transform(value, _spec.transform("robust_scale"), train=train)


def quantile_transform(
    value: IntoExpr, *, output: str = "uniform", train: IntoExpr | None = None
) -> pl.Expr:
    """Map each series onto a uniform or a normal distribution by its
    own quantiles. With ``train``, a boolean column, the quantiles come
    from the rows where it is true."""
    return _transform(value, _spec.transform("quantile_transform", output=output), train=train)


def box_cox(
    value: IntoExpr,
    lmbda: float | str = "mle",
    *,
    period: int = 0,
    by: IntoExpr | None = None,
    every: str | None = None,
    train: IntoExpr | None = None,
) -> pl.Expr:
    """Box-Cox transform. ``lmbda`` is a number or an estimator
    (``"mle"``, ``"pearsonr"``, ``"guerrero"`` with ``period``), fitted
    per group. :func:`box_cox_lambda` returns the estimate itself.
    With ``train``, a boolean column, lambda is estimated from the rows
    where it is true."""
    return _transform(value, _spec.power("box_cox", lmbda, period), by, every, train)


def inv_box_cox(value: IntoExpr, lmbda: float) -> pl.Expr:
    """Undo :func:`box_cox` for a given ``lmbda``."""
    return _transform(value, _spec.power("inv_box_cox", float(lmbda)))


def yeo_johnson(
    value: IntoExpr, lmbda: float | str = "mle", *, train: IntoExpr | None = None
) -> pl.Expr:
    """Yeo-Johnson transform. ``lmbda`` is a number, ``"mle"``, or
    ``"pearsonr"``. With ``train``, a boolean column, lambda is
    estimated from the rows where it is true."""
    return _transform(value, _spec.power("yeo_johnson", lmbda), train=train)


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


def _timed_loess(value, timestamps, span, degree, query=None):
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="timed_loess",
        args=[_expr(value), _expr(timestamps)],
        kwargs={"span": float(span), "degree": int(degree), "query": query},
        returns_scalar=query is not None,
    )


def loess(
    value: IntoExpr,
    span: float,
    *,
    degree: int = 1,
    by: IntoExpr | None = None,
    every: str | None = None,
    timestamps: IntoExpr | None = None,
) -> pl.Expr:
    """Use sorted numeric timestamps for elapsed-time smoothing within each group."""
    if timestamps is not None:
        if by is not None or every is not None:
            raise ValueError("timestamps cannot be combined with by or every")
        return _timed_loess(value, timestamps, span, degree)
    spec = _spec.transform("loess", span=float(span), degree=int(degree))
    return _transform(value, spec, by, every)


def detrend(
    value: IntoExpr,
    degree: int = 1,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
    train: IntoExpr | None = None,
) -> pl.Expr:
    """Subtract a least-squares polynomial trend. With ``train``, a
    boolean column that picks the earliest rows, the trend is fitted
    there and carried forward over the rest."""
    return _transform(value, _spec.transform("detrend", degree=int(degree)), by, every, train)


def deseasonalize(
    value: IntoExpr,
    period: int,
    *,
    mode: str = "additive",
    by: IntoExpr | None = None,
    every: str | None = None,
    train: IntoExpr | None = None,
) -> pl.Expr:
    """Remove the seasonal pattern that classical decomposition finds.
    With ``train``, a boolean column that picks the earliest rows, the
    pattern is estimated there and removed from every row."""
    spec = _spec.transform("deseasonalize", period=int(period), mode=mode)
    return _transform(value, spec, by, every, train)


_INVERTIBLE = {
    "standardize": ("transform", ()),
    "min_max_scale": ("transform", ()),
    "robust_scale": ("transform", ()),
    "quantile_transform": ("transform", ("output",)),
    "box_cox": ("power", ("lmbda", "period")),
    "yeo_johnson": ("power", ("lmbda",)),
}


def inverse_transform(
    value: IntoExpr,
    transform: str,
    /,
    *,
    reference: IntoExpr,
    train: IntoExpr | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
    **params: Any,
) -> pl.Expr:
    """Map ``value`` back to the units of ``reference``.

    ``transform`` names what was applied: ``"standardize"``,
    ``"min_max_scale"``, ``"robust_scale"``, ``"quantile_transform"``,
    ``"box_cox"``, or ``"yeo_johnson"``. Its parameters are learned
    again from ``reference`` (from its ``train`` rows, if given), with
    the same settings as keyword arguments, and then inverted. ``by``
    and ``every`` order ``reference``, which only the ``"guerrero"``
    Box-Cox estimator needs.

    ``value`` can be shorter or longer than ``reference``, so this also
    brings a forecast made on the scaled series back::

        df.group_by("store").agg(
            gp.inverse_transform(
                gp.forecast(gp.standardize("sales"), "theta", steps=12, period=12)
                .struct.field("mean"),
                "standardize",
                reference="sales",
            )
        )
    """
    if transform not in _INVERTIBLE:
        raise ValueError(
            f"inverse_transform does not know {transform!r}; it takes {', '.join(_INVERTIBLE)}"
        )
    kind, allowed = _INVERTIBLE[transform]
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(
            f"{transform} does not take {', '.join(unknown)}"
            + (f"; it takes {', '.join(allowed)}" if allowed else "")
        )
    if kind == "power":
        spec = _spec.power(transform, params.get("lmbda", "mle"), int(params.get("period", 0)))
    else:
        spec = _spec.transform(transform, **params)
    if every is not None and by is None:
        raise ValueError("`every` needs `by`, the date column it describes")
    args = [_expr(value), _expr(reference)]
    if train is not None:
        args.append(_expr(train))
    if by is not None:
        args.append(_expr(by))
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="inverse_transform",
        args=args,
        kwargs={
            "every": every,
            "spec": spec,
            "masked": train is not None,
            "ordered": by is not None,
        },
    )


# ---- decompositions --------------------------------------------------------


def seasonal_decompose(
    value: IntoExpr,
    *,
    period: int,
    mode: str = "additive",
    missing: str = "error",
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
        kwargs={"every": every, "period": period, "mode": mode, "missing": missing},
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


def acovf(
    value: IntoExpr,
    nlags: int | None = None,
    *,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Autocovariance at lags ``0..nlags``, as one list."""
    return _test([value], _spec.test("acovf", lags=nlags), by, every)


def acf_confint(
    value: IntoExpr,
    nlags: int | None = None,
    *,
    alpha: float = 0.05,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Confidence band for :func:`acf` by Bartlett's formula. Returns
    one struct with the lists ``lower`` and ``upper``. ``alpha`` is one
    minus the coverage."""
    return _test([value], _spec.test("acf_confint", lags=nlags, alpha=float(alpha)), by, every)


def periodogram(
    value: IntoExpr,
    *,
    fs: float = 1.0,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """The periodogram. Returns one struct with the lists ``freqs`` and
    ``power``. ``fs`` is the number of samples per unit of time."""
    return _test([value], _spec.test("periodogram", fs=float(fs)), by, every)


def welch(
    value: IntoExpr,
    *,
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int | None = None,
    window: str = "hann",
    detrend: str = "constant",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Welch's power spectral density, as ``scipy.signal.welch``.
    Returns one struct with the lists ``freqs`` and ``power``. The
    settings are those of :func:`gannet_ts.welch`."""
    spec = _spec.test(
        "welch",
        fs=float(fs),
        nperseg=int(nperseg),
        noverlap=noverlap,
        window=window,
        detrend=detrend,
    )
    return _test([value], spec, by, every)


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


def kolmogorov_smirnov(
    value: IntoExpr,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Kolmogorov-Smirnov test against a normal distribution with a
    known ``mean`` and ``std``. Returns one struct with ``statistic``,
    ``p_value``, and ``reject_normality``. If the two were estimated
    from the data, use :func:`lilliefors`."""
    spec = _spec.test("kolmogorov_smirnov", mean=float(mean), std_dev=float(std))
    return _test([value], spec, by, every)


def breusch_pagan(
    residuals: IntoExpr,
    *regressors: IntoExpr,
    form: str = "koenker",
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Breusch-Pagan test: does the variance of ``residuals`` move with
    the regressors? Returns one struct with ``statistic``, ``p_value``,
    ``df``, and ``reject_homoskedasticity``. ``form`` is ``"koenker"``
    or ``"original"``."""
    if not regressors:
        raise ValueError("give at least one regressor column")
    spec = _spec.test("breusch_pagan", form=form, n_series=len(regressors) + 1)
    return _test([residuals, *regressors], spec, by, every)


def white(
    residuals: IntoExpr,
    *regressors: IntoExpr,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """White's test for heteroskedasticity. Returns the same struct as
    :func:`breusch_pagan`."""
    if not regressors:
        raise ValueError("give at least one regressor column")
    spec = _spec.test("white", n_series=len(regressors) + 1)
    return _test([residuals, *regressors], spec, by, every)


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


def johansen(
    *columns: IntoExpr,
    trend: str = "c",
    lags: int = 1,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """Johansen's cointegration test on 2 to 12 columns.

    Returns one struct: ``rank``, then lists with one entry per
    eigenvalue: ``eigenvalues``, ``trace_statistics`` and
    ``max_eigen_statistics``, and their critical values at the 90%,
    95%, and 99% levels (``trace_critical_95pct`` and so on).
    ``eigenvectors`` is one flat list, vector after vector.
    """
    if len(columns) < 2:
        raise ValueError("give at least two columns")
    spec = _spec.test("johansen", regression=trend, lags=int(lags), n_series=len(columns))
    return _test(list(columns), spec, by, every)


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
    features: Iterable[str] | None = None,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """The catch22 features. Returns one struct with a field per
    feature. In ``group_by(...).agg(...)`` follow it with
    ``.unnest(...)`` for one row of features per group.

    ``features`` computes only the ones named, by long or short name."""
    spec = _spec.test(
        "catch22",
        short_names=bool(short_names),
        features=None if features is None else [str(name) for name in features],
    )
    return _test([value], spec, by, every)


def catch24(
    value: IntoExpr,
    *,
    short_names: bool = False,
    by: IntoExpr | None = None,
    every: str | None = None,
) -> pl.Expr:
    """catch22 plus the mean and the standard deviation."""
    return _test([value], _spec.test("catch24", short_names=bool(short_names)), by, every)


# ---- regressor columns -----------------------------------------------------


def _time(start: int) -> pl.Expr:
    return pl.int_range(pl.len(), dtype=pl.Int64) + int(start)


def linear_trend(*, start: int = 0) -> pl.Expr:
    """A straight-line trend: ``start + 1, start + 2, ...`` down the
    rows, as they arrive. Sort by time first.

    Use ``start=0`` on the rows you fit and ``start`` equal to their
    count on the rows you forecast, and the two line up. The same goes
    for :func:`seasonal_dummies` and :func:`fourier_terms`.
    """
    return (_time(start) + 1).cast(pl.Float64).alias("trend")


def seasonal_dummies(period: int, *, start: int = 0) -> list[pl.Expr]:
    """Seasonal dummy columns ``season_1`` to ``season_{period - 1}``:
    1 where the row falls in that season and 0 elsewhere. The first
    season is left out so the columns can sit beside an intercept."""
    period = int(period)
    if period < 2:
        raise ValueError(f"period must be at least 2, got {period}")
    season = _time(start) % period
    return [
        (season == i).cast(pl.Float64).alias(f"season_{i}") for i in range(1, period)
    ]


def fourier_terms(period: float, k: int, *, start: int = 0) -> list[pl.Expr]:
    """Fourier columns ``sin_j`` and ``cos_j`` for ``j = 1..k``: a
    smooth seasonal pattern in a few columns. ``period`` need not be
    whole. At ``k = period / 2`` the last sine is zero everywhere and
    is left out."""
    period, k = float(period), int(k)
    if not (math.isfinite(period) and period > 0):
        raise ValueError(f"period must be finite and positive, got {period}")
    if 2 * k > period:
        raise ValueError(f"k must be at most period / 2, got {k} for period {period}")
    t = _time(start).cast(pl.Float64)
    columns: list[pl.Expr] = []
    for j in range(1, k + 1):
        angle = pl.lit(2.0 * math.pi * j) * t / period
        if 2 * j != period:
            columns.append(angle.sin().alias(f"sin_{j}"))
        columns.append(angle.cos().alias(f"cos_{j}"))
    return columns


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
# ---- Clustering and distances ----------------------------------------------


def _series_column(column: IntoExpr) -> pl.Expr:
    """A list or array column, as lists of floats."""
    return _expr(column).cast(pl.List(pl.Float64))


def _cluster(name, series, k, *, metric="euclidean", window=None, gamma=1.0, max_iter, n_init, tol=0.0, seed, barycenter_iter=0, init=None) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name=name,
        args=[_series_column(series)],
        kwargs={
            "k": k,
            "metric": metric,
            "window": window,
            "gamma": float(gamma),
            "max_iter": max_iter,
            "n_init": n_init,
            "tol": float(tol),
            "seed": seed,
            "barycenter_iter": barycenter_iter,
            "init": init,
        },
    )


def kmeans(
    series: IntoExpr,
    k: int,
    *,
    metric: str = "euclidean",
    window: int | None = None,
    gamma: float = 1.0,
    max_iter: int = 50,
    n_init: int = 1,
    tol: float = 1e-6,
    seed: int = 0,
    barycenter_iter: int = 10,
) -> pl.Expr:
    """k-means over the rows of a column that holds one series per row.

    The column is a ``List`` or ``Array`` of numbers. Returns a
    ``UInt32`` cluster label per row, aligned with the rows. With
    ``.over(...)`` each group is clustered on its own. The options are
    those of :func:`gannet_ts.kmeans`. A null row, or a null inside a
    series, is an error.
    """
    return _cluster(
        "kmeans",
        series,
        k,
        metric=metric,
        window=window,
        gamma=gamma,
        max_iter=max_iter,
        n_init=n_init,
        tol=tol,
        seed=seed,
        barycenter_iter=barycenter_iter,
    )


def kshape(series: IntoExpr, k: int, *, max_iter: int = 100, n_init: int = 1, seed: int = 0) -> pl.Expr:
    """k-Shape over the rows of a column that holds one series per row.
    Same output as :func:`kmeans`. The series must all be the same
    length. The options are those of :func:`gannet_ts.kshape`."""
    return _cluster("kshape", series, k, metric="sbd", max_iter=max_iter, n_init=n_init, seed=seed)


def kmedoids(
    series: IntoExpr,
    k: int,
    *,
    metric: str = "dtw",
    window: int | None = None,
    gamma: float = 1.0,
    max_iter: int = 100,
    n_init: int = 1,
    seed: int = 0,
    init: str = "build",
) -> pl.Expr:
    """k-medoids over the rows of a column that holds one series per
    row. Same output as :func:`kmeans`. The options are those of
    :func:`gannet_ts.kmedoids`."""
    return _cluster(
        "kmedoids",
        series,
        k,
        metric=metric,
        window=window,
        gamma=gamma,
        max_iter=max_iter,
        n_init=n_init,
        seed=seed,
        init=init,
    )


def _pair_distance(a, b, metric, window=None, gamma=1.0) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="pair_distance",
        args=[_series_column(a), _series_column(b)],
        kwargs={"metric": metric, "window": window, "gamma": float(gamma)},
        is_elementwise=True,
    )


def dtw(a: IntoExpr, b: IntoExpr, *, window: int | None = None) -> pl.Expr:
    """DTW distance between the series in two list columns, row by row.

    Returns ``Float64``, null where either row is null. A one-row side
    (such as a literal reference series) is compared with every row of
    the other. ``window`` is as in :func:`gannet_ts.dtw`.
    """
    return _pair_distance(a, b, "dtw", window=window)


def soft_dtw(a: IntoExpr, b: IntoExpr, *, gamma: float = 1.0) -> pl.Expr:
    """Soft-DTW between the series in two list columns, row by row. Same
    output as :func:`dtw`."""
    return _pair_distance(a, b, "soft_dtw", gamma=gamma)


def sbd(a: IntoExpr, b: IntoExpr) -> pl.Expr:
    """Shape-based distance between the series in two list columns, row
    by row. Same output as :func:`dtw`."""
    return _pair_distance(a, b, "sbd")


def anomaly_scores(value: IntoExpr, *, method: str = "hampel", window: int = 7, period: int = 0,
                   by: IntoExpr | None = None, every: str | None = None) -> pl.Expr:
    """Offline anomaly scores in the input's row order."""
    return _transform(value, _spec.anomaly(method, window, period), by, every)


def detect_anomalies(value: IntoExpr, *, threshold: float = 3., **options: Any) -> pl.Expr:
    """Boolean mask of scores strictly above the threshold."""
    return anomaly_scores(value, **options) > _spec.anomaly_threshold(threshold)


def change_points(value: IntoExpr, *, penalty: float, min_size: int = 2, method: str = "pelt",
                  by: IntoExpr | None = None, every: str | None = None) -> pl.Expr:
    """Zero-based positions of new segments in time order within each group."""
    return register_plugin_function(
        plugin_path=_LIB, function_name="change_points", args=_args(value, by, every),
        kwargs=dict(method=method, penalty=float(penalty), min_size=min_size, every=every),
        changes_length=True,
    )


def dtw_knn_regression(value: IntoExpr, model: DtwKnnRegressor) -> pl.Expr:
    """Predict one numeric response per list row using a trained DTW regressor."""
    return register_plugin_function(
        plugin_path=_LIB, function_name="dtw_knn_regression", args=[_series_column(value)],
        kwargs=dict(train=[row.tolist() for row in model._train], **model._options),
        is_elementwise=True,
    )


def dtw_knn(value: IntoExpr, model: DtwKnn) -> pl.Expr:
    """Classify each list row with an existing gannet_ts.dtw_knn fit."""
    codes = register_plugin_function(
        plugin_path=_LIB, function_name="dtw_knn", args=[_series_column(value)],
        kwargs=dict(train=[row.tolist() for row in model._train], **model._options),
        is_elementwise=True,
    )
    return codes.replace_strict(dict(enumerate(model.classes.tolist())))


def auto_ets_forecast(value: IntoExpr, *, steps: int, period: int = 0, **options: Any) -> pl.Expr:
    """Select an ETS model by AICc per group."""
    return forecast(value, "auto_ets", steps=steps, period=period, **options)


def direct_forecast(value: IntoExpr, *, steps: int, lags: Iterable[int], ridge: float = 0., **options: Any) -> pl.Expr:
    """Fit a separate lag regression for each forecast lead."""
    return forecast(value, "direct", steps=steps, horizon=steps, lags=lags, ridge=ridge, **options)


def multi_output_forecast(value: IntoExpr, *, steps: int, lags: Iterable[int], ridge: float = 0., **options: Any) -> pl.Expr:
    """Forecast all leads from a shared training design."""
    return forecast(value, "multi_output", steps=steps, horizon=steps, lags=lags, ridge=ridge, **options)

def _numeric(
    value: IntoExpr,
    op: str,
    *,
    scalar: bool = False,
    resize: bool = False,
    **params: object,
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="numeric_series",
        args=[_expr(value)],
        kwargs={"settings": json.dumps(dict(op=op, **params))},
        returns_scalar=scalar,
        changes_length=resize,
    )


def mean(value: IntoExpr) -> pl.Expr:
    """Compute the mean of a series."""
    return _numeric(value, "mean", scalar=True)


def median(value: IntoExpr) -> pl.Expr:
    """Compute the median of a series."""
    return _numeric(value, "median", scalar=True)


def variance(value: IntoExpr, ddof: int = 1) -> pl.Expr:
    """Compute the variance of a series."""
    return _numeric(value, "variance", ddof=ddof, scalar=True)


def std_dev(value: IntoExpr, ddof: int = 1) -> pl.Expr:
    """Compute the std dev of a series."""
    return _numeric(value, "std_dev", ddof=ddof, scalar=True)


def skewness(value: IntoExpr) -> pl.Expr:
    """Compute the skewness of a series."""
    return _numeric(value, "skewness", scalar=True)


def kurtosis(value: IntoExpr) -> pl.Expr:
    """Compute the kurtosis of a series."""
    return _numeric(value, "kurtosis", scalar=True)


def quantile(value: IntoExpr, q: float) -> pl.Expr:
    """Compute the quantile of a series."""
    return _numeric(value, "quantile", q=q, scalar=True)


def quantiles(value: IntoExpr, qs: Iterable[float]) -> pl.Expr:
    """Compute the quantiles of a series."""
    return _numeric(value, "quantiles", qs=list(qs), resize=True)


def loess_at(
    value: IntoExpr, x: float, span: float, degree: int = 1, *, timestamps: IntoExpr | None = None
) -> pl.Expr:
    """Evaluate LOESS at x in timestamp units or, by default, row positions."""
    if timestamps is not None:
        return _timed_loess(value, timestamps, span, degree, float(x))
    return _numeric(value, "loess_at", x=x, span=span, degree=degree, scalar=True)


def catch_feature(value: IntoExpr, name: str) -> pl.Expr:
    """Evaluate a single catch22 or catch24 feature by short or full name."""
    return _numeric(value, "catch_feature", name=name, scalar=True)


def dn_histogram_mode(value: IntoExpr, bins: int = 5) -> pl.Expr:
    """Histogram mode on the supplied values, without standardization."""
    return _numeric(value, "dn_histogram_mode", bins=bins, scalar=True)


def welch_centroid(value: IntoExpr) -> pl.Expr:
    """Welch spectral centroid on the supplied values."""
    return _numeric(value, "welch_centroid", scalar=True)


def rolling_sum(value: IntoExpr, window: int) -> pl.Expr:
    """Trailing sum with NaN for incomplete windows."""
    return _numeric(value, "rolling_sum", window=window)


def rolling_mean(value: IntoExpr, window: int) -> pl.Expr:
    """Trailing mean with NaN for incomplete windows."""
    return _numeric(value, "rolling_mean", window=window)


def rolling_min(value: IntoExpr, window: int) -> pl.Expr:
    """Trailing min with NaN for incomplete windows."""
    return _numeric(value, "rolling_min", window=window)


def rolling_max(value: IntoExpr, window: int) -> pl.Expr:
    """Trailing max with NaN for incomplete windows."""
    return _numeric(value, "rolling_max", window=window)


def rolling_median(value: IntoExpr, window: int) -> pl.Expr:
    """Trailing median with NaN for incomplete windows."""
    return _numeric(value, "rolling_median", window=window)


def rolling_std(value: IntoExpr, window: int, ddof: int = 1) -> pl.Expr:
    """Trailing std with NaN for incomplete windows."""
    return _numeric(value, "rolling_std", window=window, ddof=ddof)


def rolling_var(value: IntoExpr, window: int, ddof: int = 1) -> pl.Expr:
    """Trailing var with NaN for incomplete windows."""
    return _numeric(value, "rolling_var", window=window, ddof=ddof)


def rolling_quantile(value: IntoExpr, window: int, q: float) -> pl.Expr:
    """Trailing quantile with NaN for incomplete windows."""
    return _numeric(value, "rolling_quantile", window=window, q=q)


def rfft(value: IntoExpr) -> pl.Expr:
    """Real FFT as alternating real and imaginary values."""
    return _numeric(value, "rfft", resize=True)


def irfft(value: IntoExpr, n: int) -> pl.Expr:
    """Inverse of the interleaved real and imaginary values returned by rfft."""
    return _numeric(value, "irfft", n=n, resize=True)


def rfftfreq(value: IntoExpr, fs: float = 1.0) -> pl.Expr:
    """Frequencies of the real FFT bins at sampling frequency fs."""
    return _numeric(value, "rfftfreq", fs=fs, resize=True)


def _panel(op, *columns, matrix=False, scalar=False, **kwargs):
    return register_plugin_function(
        plugin_path=_LIB,
        function_name="panel_matrix" if matrix else "panel_vector",
        args=[_expr(c) for c in columns],
        kwargs={"op": op, **kwargs},
        changes_length=not scalar,
        returns_scalar=scalar,
    )


def regression_fitted(target, *predictors, method="ols", penalty=0.0):
    """Fitted values of an OLS, ridge or lasso regression."""
    return _panel(
        "regression_fitted", target, *predictors, method=method, penalty=penalty
    )


def regression_residuals(target, *predictors, method="ols", penalty=0.0):
    """One residual per row, in the order supplied."""
    return _panel(
        "regression_residuals", target, *predictors, method=method, penalty=penalty
    )


def arima_ljung_box(value, lags, *, order, **params):
    """Return Q, p-value and df after the fitted model's warmup."""
    return _panel(
        "arima_ljung_box",
        value,
        model=_spec.model_spec("arima", dict(order=order, **params)),
        lags=lags,
    )


def expanding_window_split(value, initial_train, horizon, *, step=None, gap=0):
    """List rows of train start/stop and test start/stop, excluding the stops."""
    return _panel(
        "expanding",
        value,
        matrix=True,
        train=initial_train,
        horizon=horizon,
        step=step,
        gap=gap,
    )


def sliding_window_split(value, train_size, horizon, *, step=None, gap=0):
    """Sliding train and test bounds with exclusive stops."""
    return _panel(
        "sliding",
        value,
        matrix=True,
        train=train_size,
        horizon=horizon,
        step=step,
        gap=gap,
    )


def lag_backtest_mae(
    value, *predictors, lags, initial_train, horizon, step=None, gap=0, **options
):
    """Per-fold MAE with future predictors covering the gap and the test window."""
    return _panel(
        "lag_backtest",
        value,
        *predictors,
        lag=_spec.lag_terms(lags, **options),
        train=initial_train,
        horizon=horizon,
        step=step,
        gap=gap,
    )


def euclidean(a, b):
    """Euclidean distances between corresponding list rows."""
    return _pair_distance(a, b, "euclidean")


def lb_keogh(a, b, window):
    """Lower bounds on DTW distances between corresponding list rows."""
    return _pair_distance(a, b, "lb_keogh", window=window)


def soft_dtw_divergence(a, b, *, gamma=1.0):
    """Soft DTW divergence between corresponding list rows."""
    return _pair_distance(a, b, "soft_dtw_divergence", gamma=gamma)


def dtw_path(a, b, window=None):
    """DTW distance followed by alternating indices, for two numeric columns."""
    return _panel("dtw_path", a, b, window=window)


def sbd_with_shift(a, b):
    """Shape distance and best shift of two numeric columns."""
    return _panel("sbd_with_shift", a, b)


def pairwise_distances(series, *, metric="euclidean", window=None, gamma=1.0):
    """One list of distances per series in a list column."""
    return _panel(
        "pairwise", series, matrix=True, metric=metric, window=window, gamma=gamma
    )


def cross_distances(a, b, *, metric="euclidean", window=None, gamma=1.0):
    """Distances from every list in a to every list in b."""
    return _panel("cross", a, b, matrix=True, metric=metric, window=window, gamma=gamma)


def euclidean_barycenter(series):
    """Pointwise average of the series in a list column."""
    return _panel("euclidean_barycenter", series)


def shape_extraction(series):
    """Representative shape of a list column."""
    return _panel("shape_extraction", series)


def dba(series, *, init=None, weights=None):
    """DTW barycenter of a list column."""
    if weights is not None and init is None:
        raise ValueError("weights require init")
    return _panel(
        "dba", series, init=None if init is None else list(init), weights=weights
    )


def soft_dtw_barycenter(series, *, gamma=1.0, init=None, weights=None):
    """Soft DTW barycenter of a list column."""
    if weights is not None and init is None:
        raise ValueError("weights require init")
    return _panel(
        "soft_dtw_barycenter",
        series,
        gamma=gamma,
        init=None if init is None else list(init),
        weights=weights,
    )


def kmeans_predict(
    series, new_series, k, *, metric="euclidean", window=None, gamma=1.0, seed=0
):
    """Train on the first list column and predict labels for the second."""
    return _panel(
        "kmeans_predict",
        series,
        new_series,
        k=k,
        metric=metric,
        window=window,
        gamma=gamma,
        seed=seed,
    )


def kmedoids_precomputed(dist, k):
    """Cluster a square distance matrix and return labels."""
    return _panel("kmedoids_precomputed", dist, k=k).cast(pl.UInt32)


def silhouette_samples(dist, labels):
    """Silhouette of every row of a distance matrix."""
    return _panel("silhouette_samples", dist, labels)


def silhouette_score(dist, labels):
    """Average silhouette of a clustering."""
    return _panel("silhouette_score", dist, labels, scalar=True)


def adjusted_rand_index(a, b):
    """Agreement of two label columns, adjusted for chance."""
    return _panel("adjusted_rand_index", a, b, scalar=True)


def lag_matrix(value: IntoExpr, lags: Iterable[int]) -> pl.Expr:
    """List rows containing the target followed by its lags in caller order.

    Rows without a full history are omitted within each group.
    """
    return _panel("lag_matrix", value, matrix=True, offsets=list(lags))


def catch22_batch(
    series: IntoExpr, *, features: Iterable[str] | None = None
) -> pl.Expr:
    """Compute one feature list per series using reusable Rust workspaces."""
    return _panel(
        "catch22_batch",
        series,
        matrix=True,
        features=None if features is None else list(features),
    )

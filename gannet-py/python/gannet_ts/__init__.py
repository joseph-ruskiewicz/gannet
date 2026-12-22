"""Fast time-series analysis, backed by the gannet Rust crate.

The functions here take any one-dimensional sequence of numbers (a
list, a NumPy array, a pandas or Polars column) and return plain Python
objects holding NumPy arrays. The clustering functions take a
collection of series: a 2-D array with one series per row, or a list
of 1-D arrays that may differ in length.

For Polars expressions that run inside ``group_by`` and lazy queries,
see :mod:`gannet_ts.polars`.
"""

from __future__ import annotations

import json

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from ._common import dated as _dated_forecast, training_columns as _training_columns, future_columns as _future_columns
from ._calendar import resolve_period
from numpy.typing import ArrayLike

from gannet_ts import _internal, _spec, datasets
from gannet_ts._numeric import (
    mean,
    median,
    variance,
    std_dev,
    skewness,
    kurtosis,
    quantile,
    quantiles,
    loess_at,
    catch_feature,
    dn_histogram_mode,
    welch_centroid,
    rolling_sum,
    rolling_mean,
    rolling_min,
    rolling_max,
    rolling_median,
    rolling_std,
    rolling_var,
    rolling_quantile,
    rfft,
    irfft,
    rfftfreq,
)
from gannet_ts._common import Decomposition, Forecast, _flat, _matrix, _predictors, _series
from gannet_ts._features import LagMatrix, fourier_terms, lag_matrix, linear_trend, seasonal_dummies
from gannet_ts._metrics import (
    coverage,
    mae,
    mape,
    mase,
    mse,
    pinball_loss,
    r2_score,
    rmse,
    rmsse,
    smape,
    winkler_score,
)
from gannet_ts._models import (
    Backtest,
    BacktestFold,
    Fit,
    Model,
    arima_forecast,
    backtest,
    croston_forecast,
    drift_forecast,
    expanding_window_split,
    fit,
    forecast,
    historic_average_forecast,
    holt_winters_forecast,
    naive_forecast,
    sliding_window_split,
    stl_forecast,
    theta_forecast,
)
from gannet_ts._spec import lag_terms as _lag_terms
from gannet_ts._stats import (
    CATCH22_NAMES,
    CATCH24_NAMES,
    ArchLmResult,
    CanovaHansenResult,
    CointegrationResult,
    GrangerResult,
    HeteroskedasticityResult,
    JohansenResult,
    KpssResult,
    LjungBoxResult,
    MstlDecomposition,
    NormalityResult,
    PeriodCandidate,
    PhillipsPerronResult,
    SeasonalityResult,
    Spectrum,
    ZivotAndrewsResult,
    acf,
    acf_confint,
    acovf,
    arch_lm,
    breusch_pagan,
    canova_hansen,
    catch22,
    catch22_batch,
    catch24,
    ccf,
    engle_granger,
    find_periods,
    friedman_test,
    granger_causality,
    jarque_bera,
    johansen,
    kolmogorov_smirnov,
    kpss,
    kruskal_wallis_test,
    lilliefors,
    ljung_box,
    mstl,
    ndiffs,
    nsdiffs,
    pacf,
    periodogram,
    phillips_perron,
    qs_test,
    seasonal_decompose,
    seasonal_strength,
    shapiro_wilk,
    welch,
    white,
    zivot_andrews,
)
from gannet_ts._transforms import (
    BoxCox,
    Deseasonalizer,
    Detrender,
    Differencer,
    MinMaxScaler,
    QuantileTransformer,
    RobustScaler,
    SeasonalDifferencer,
    StandardScaler,
    YeoJohnson,
    backward_fill,
    box_cox,
    center,
    deseasonalize,
    detrend,
    difference,
    ewma,
    forward_fill,
    inv_box_cox,
    inv_yeo_johnson,
    linear_interpolate,
    loess,
    min_max_scale,
    quantile_transform,
    robust_scale,
    seasonal_difference,
    sma,
    standardize,
    yeo_johnson,
)
from gannet_ts._workflows import (
    ComparisonResult,
    Conformal,
    Ensemble,
    GridSearch,
    ModelSearch,
    Pipeline,
    compare_models,
    grid_search,
)

from ._python_workflow import Bootstrap
from ._reduction import make_reduction, fit_global
from ._persistence import save_model, load_model

__version__: str = _internal.__version__

__all__ = [
    "datasets",
    "CatchWorkspace",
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

    "Bootstrap",
    "make_reduction",
    "fit_global",
    "save_model",
    "load_model",
    "DtwKnnRegressor",
    "dtw_knn_regression",
    "Catch22Classifier",
    "catch22_classifier",
    "MiniRocketClassifier",
    "minirocket_classifier",
    "DtwKnn",
    "anomaly_scores",
    "detect_anomalies",
    "change_points",
    "dtw_knn",
    "auto_ets_forecast",
    "direct_forecast",
    "multi_output_forecast",
    "ComparisonResult",
    "Conformal",
    "Ensemble",
    "GridSearch",
    "ModelSearch",
    "Pipeline",
    "compare_models",
    "grid_search",
    "CATCH22_NAMES",
    "CATCH24_NAMES",
    "AdfResult",
    "ArchLmResult",
    "Backtest",
    "BacktestFold",
    "BoxCox",
    "CanovaHansenResult",
    "CointegrationResult",
    "Decomposition",
    "Deseasonalizer",
    "Detrender",
    "Differencer",
    "Fit",
    "Forecast",
    "GrangerResult",
    "HeteroskedasticityResult",
    "JohansenResult",
    "KpssResult",
    "LagMatrix",
    "LagRegression",
    "LjungBoxResult",
    "MinMaxScaler",
    "Model",
    "MstlDecomposition",
    "NormalityResult",
    "OcsbResult",
    "PeriodCandidate",
    "PhillipsPerronResult",
    "QuantileTransformer",
    "Regression",
    "RobustScaler",
    "SeasonalDifferencer",
    "SeasonalityResult",
    "Spectrum",
    "StandardScaler",
    "YeoJohnson",
    "ZivotAndrewsResult",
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
    "breusch_pagan",
    "canova_hansen",
    "catch22",
    "catch22_batch",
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
    "expanding_window_split",
    "find_periods",
    "fit",
    "forecast",
    "forward_fill",
    "fourier_terms",
    "friedman_test",
    "granger_causality",
    "historic_average_forecast",
    "holt_winters_forecast",
    "inv_box_cox",
    "inv_yeo_johnson",
    "jarque_bera",
    "johansen",
    "kolmogorov_smirnov",
    "kpss",
    "kruskal_wallis_test",
    "lag_matrix",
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
    "seasonal_decompose",
    "seasonal_difference",
    "seasonal_dummies",
    "seasonal_naive_forecast",
    "seasonal_strength",
    "shapiro_wilk",
    "sliding_window_split",
    "sma",
    "smape",
    "standardize",
    "stl",
    "stl_forecast",
    "theta_forecast",
    "welch",
    "white",
    "winkler_score",
    "yeo_johnson",
    "zivot_andrews",
    "KMeans",
    "KMedoids",
    "KMedoidsAssignment",
    "KShape",
    "adjusted_rand_index",
    "cross_distances",
    "dba",
    "dtw",
    "dtw_path",
    "euclidean",
    "euclidean_barycenter",
    "kmeans",
    "kmedoids",
    "kmedoids_precomputed",
    "kshape",
    "lb_keogh",
    "pairwise_distances",
    "sbd",
    "sbd_with_shift",
    "shape_extraction",
    "silhouette_samples",
    "silhouette_score",
    "soft_dtw",
    "soft_dtw_barycenter",
    "soft_dtw_divergence",
]


@dataclass(frozen=True)
class AdfResult:
    """Result of an augmented Dickey-Fuller test."""

    statistic: float
    p_value: float
    lags_used: int
    n_obs: int
    #: Critical values at the 1%, 5%, and 10% levels.
    critical_values: dict[str, float]
    #: True when the unit root is rejected at the 5% level.
    reject_unit_root: bool


@dataclass(frozen=True)
class OcsbResult:
    """Result of an OCSB test for a seasonal unit root."""

    statistic: float
    #: Critical value at the 5% level, the only level available.
    critical_5pct: float
    lags_used: int
    #: True when the seasonal unit root stands (``statistic >
    #: critical_5pct``): the series needs a seasonal difference.
    seasonal_unit_root: bool


@dataclass(frozen=True)
class Regression:
    """A fitted linear regression: ``y ≈ intercept + x @ coefficients``."""

    intercept: float
    #: One per column of ``x``.
    coefficients: np.ndarray
    #: Standard errors, t-statistics, and two-sided p-values. All NaN
    #: for ridge and lasso, whose estimates are biased on purpose.
    intercept_std_error: float
    std_errors: np.ndarray
    t_statistics: np.ndarray
    p_values: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r_squared: float
    adj_r_squared: float
    #: Residual variance: the sum of squared residuals over ``df_residual``.
    sigma2: float
    df_residual: int

    def predict(self, x: ArrayLike) -> np.ndarray:
        """Predictions for new rows of the same columns."""
        return self.intercept + _matrix(x, len(self.coefficients)) @ self.coefficients


def _regression_result(output: tuple) -> Regression:
    *parts, summary = output
    return Regression(*parts, *summary)


def _regression(
    y: ArrayLike, x: ArrayLike, method: str, alpha: float, fit_intercept: bool
) -> Regression:
    y, x = _series(y), _matrix(x)
    if x.shape[0] != len(y):
        raise ValueError(f"x has {x.shape[0]} rows but y has {len(y)} values")
    return _regression_result(
        _internal.regression(y, _flat(x), x.shape[1], method, alpha, fit_intercept)
    )


def linear_regression(y: ArrayLike, x: ArrayLike, *, fit_intercept: bool = True) -> Regression:
    """Ordinary least squares of ``y`` on the columns of ``x``.

    ``x`` has one row per observation and one column per regressor. The
    result carries standard errors and p-values, and matches statsmodels'
    ``OLS``. Collinear columns raise ``ValueError``.
    """
    return _regression(y, x, "ols", 0.0, fit_intercept)


def ridge(y: ArrayLike, x: ArrayLike, alpha: float, *, fit_intercept: bool = True) -> Regression:
    """Ridge regression: least squares with a penalty of ``alpha`` times
    the sum of squared coefficients. Matches scikit-learn's
    ``Ridge(alpha=alpha)``. Put the columns on a common scale first."""
    return _regression(y, x, "ridge", alpha, fit_intercept)


def lasso(y: ArrayLike, x: ArrayLike, alpha: float, *, fit_intercept: bool = True) -> Regression:
    """Lasso regression, which sets the weakest coefficients to exactly
    zero. Matches scikit-learn's ``Lasso(alpha=alpha)``. Put the columns
    on a common scale first."""
    return _regression(y, x, "lasso", alpha, fit_intercept)


class LagRegression:
    """A fitted regression on lags, from :func:`lag_regression`.

    Fit once, then forecast as often as needed.
    """

    def __init__(self, model: _internal.LagModel, n_obs: int) -> None:
        self._model = model
        self._n_obs = n_obs
        #: The underlying regression: coefficients, standard errors,
        #: p-values, R². Its ``fitted`` and ``residuals`` start at the
        #: first observation with a full history.
        self.regression: Regression = _regression_result(model.regression())
        #: A name for each coefficient: ``lag_1``, ``rolling_mean_7``,
        #: ``trend``, ``season_1``, ``sin_1``, ``cos_1``, ``predictor_0``.
        self.terms: list[str] = model.terms()

    @property
    def intercept(self) -> float:
        return self.regression.intercept

    @property
    def coefficients(self) -> dict[str, float]:
        """Each coefficient by term name."""
        return dict(zip(self.terms, self.regression.coefficients.tolist()))

    @_dated_forecast
    def forecast(
        self,
        steps: int | None = None,
        *,
        future_predictors: ArrayLike | None = None,
        exog_future: ArrayLike | None = None,
        level: float = 95.0,
    ) -> Forecast:
        """Forecast ``steps`` ahead, feeding each prediction back in as
        the next step's lag.

        A model fitted with ``predictors`` needs ``future_predictors``, the same
        columns for the forecast period. Its row count is the number of
        steps.
        """
        future_predictors = _predictors(future_predictors, exog_future, future=True)
        future_predictors = _future_columns(self, future_predictors)
        n_predictors = self._model.n_predictors()
        if n_predictors == 0:
            if future_predictors is not None:
                raise ValueError("the model was fitted without `predictors`")
            if steps is None:
                raise ValueError("`steps` is required")
            future = np.empty((0, 0))
        else:
            if future_predictors is None:
                raise ValueError("the model was fitted with `predictors`, so it needs `future_predictors`")
            future = _matrix(future_predictors, n_predictors)
            if steps is not None and steps != future.shape[0]:
                raise ValueError(f"steps is {steps} but future_predictors has {future.shape[0]} rows")
            steps = future.shape[0]
        return Forecast(*self._model.forecast(steps, level, _flat(future)))

    def __repr__(self) -> str:
        return f"LagRegression(terms={self.terms}, n_obs={self._n_obs})"


def lag_regression(
    y: ArrayLike,
    *,
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
    predictors: ArrayLike | None = None,
    exog: ArrayLike | None = None,
) -> LagRegression:
    """Regress a series on its own lags.

    ``lags=[1, 2, 12]`` uses the last two values and the one twelve
    back. With ``lags=range(1, p + 1)`` this is an AR(p) model fitted by
    least squares, as statsmodels' ``AutoReg`` does.

    Optional terms, all carried forward by the forecast:

    - ``rolling_means=[7]`` adds the mean of the previous 7 values.
    - ``trend=True`` adds a straight-line time trend.
    - ``seasonal_dummies=7`` adds a level per season of that period.
    - ``fourier=(365.25, 3)`` adds 3 sine and cosine pairs of that period.
    - ``ridge`` or ``lasso`` set a penalty. Lasso drops weak lags.

    ``predictors`` holds outside regressors, one row per observation.
    Forecasting then needs their future values.
    """
    calendar = getattr(y, "_calendar", None)
    predictors, names = _training_columns(y, predictors)
    y = _series(y)
    terms = _lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    predictors = _predictors(predictors, exog)
    past = np.empty((0, 0)) if predictors is None else _matrix(predictors)
    if predictors is not None and past.shape[0] != len(y):
        raise ValueError(f"predictors has {past.shape[0]} rows but y has {len(y)} values")
    model = _internal.lag_regression(
        y,
        terms["lags"],
        terms["rolling_means"],
        terms["trend"],
        terms["seasonal_dummies"],
        (terms["fourier_period"], terms["fourier_k"]),
        (terms["ridge"], terms["lasso"]),
        terms["fit_intercept"],
        _flat(past),
        past.shape[1],
    )
    result = LagRegression(model, len(y))
    result._calendar = calendar
    result._predictor_names = names
    if names:
        result.terms = [names[int(k[10:])] if k.startswith("predictor_") else k for k in result.terms]
    if exog is not None:
        # Preserve coefficient keys for callers using the legacy keyword.
        result.terms = [name.replace("predictor_", "exog_") for name in result.terms]
    return result


def lag_regression_forecast(
    y: ArrayLike,
    steps: int | None = None,
    *,
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
    predictors: ArrayLike | None = None,
    future_predictors: ArrayLike | None = None,
    exog: ArrayLike | None = None,
    exog_future: ArrayLike | None = None,
    level: float = 95.0,
) -> Forecast:
    """Fit :func:`lag_regression` and forecast in one call. The options
    are the same. ``predictors`` and ``future_predictors`` go together."""
    predictors = _predictors(predictors, exog)
    future_predictors = _predictors(future_predictors, exog_future, future=True)
    if (predictors is None) != (future_predictors is None):
        raise ValueError("`predictors` and `future_predictors` go together")
    if predictors is None and steps is None:
        raise ValueError("`steps` is required without `future_predictors`")
    model = lag_regression(
        y,
        lags=lags,
        rolling_means=rolling_means,
        trend=trend,
        seasonal_dummies=seasonal_dummies,
        fourier=fourier,
        ridge=ridge,
        lasso=lasso,
        fit_intercept=fit_intercept,
        predictors=predictors,
    )
    return model.forecast(steps, future_predictors=future_predictors, level=level)


def auto_arima_forecast(
    y: ArrayLike,
    steps: int,
    *,
    period: int | None = None,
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
) -> Forecast:
    """Pick an ARIMA model by stepwise search and forecast ``steps`` ahead.

    ``period`` is the length of the seasonal cycle (12 for monthly data
    with a yearly pattern). Datasets supply their period by default. Pass 0 for a non-seasonal model.
    ``level`` is the coverage of the prediction interval, in percent.
    """
    return forecast(
        y,
        steps,
        "auto_arima",
        period=period,
        level=level,
        max_p=max_p,
        max_d=max_d,
        max_q=max_q,
        max_seasonal_p=max_seasonal_p,
        max_seasonal_d=max_seasonal_d,
        max_seasonal_q=max_seasonal_q,
        method=method,
        include_constant=include_constant,
        max_iter=max_iter,
    )


def seasonal_naive_forecast(
    y: ArrayLike, steps: int, *, period: int | None = None, level: float = 95.0
) -> Forecast:
    """Forecast by repeating the last season. The baseline to beat."""
    return Forecast(
        *_internal.seasonal_naive_forecast(_series(y), resolve_period(y, period, cycles=1), steps, level)
    )._dated(y)


def stl(
    y: ArrayLike,
    period: int | None = None,
    *,
    seasonal_window: int | str | None = None,
    trend_window: int | None = None,
    inner_iters: int | None = None,
    outer_iters: int | None = None,
    mode: str = "additive",
    seasonal_jump: int | None = None,
    trend_jump: int | None = None,
    low_pass_jump: int | None = None,
    missing: str = "error",
) -> Decomposition:
    """STL decomposition. Omit period to use a dataset’s fixed seasonal cycle."""
    return Decomposition(
        *_internal.stl(
            _series(y),
            resolve_period(y, period, cycles=2),
            json.dumps(
                _spec.stl_settings(
                    seasonal_window=seasonal_window,
                    trend_window=trend_window,
                    inner_iters=inner_iters,
                    outer_iters=outer_iters,
                    mode=mode,
                    seasonal_jump=seasonal_jump,
                    trend_jump=trend_jump,
                    low_pass_jump=low_pass_jump,
                    missing=missing,
                )
            ),
        )
    )


def adf(
    y: ArrayLike,
    *,
    regression: str = "c",
    max_lag: int | None = None,
    lag_selection: str = "aic",
) -> AdfResult:
    """Augmented Dickey-Fuller test. The null hypothesis is a unit root."""
    statistic, p_value, lags_used, n_obs, critical, reject = _internal.adf(
        _series(y),
        json.dumps(
            dict(regression=regression, max_lag=max_lag, lag_selection=lag_selection)
        ),
    )
    return AdfResult(
        statistic=statistic,
        p_value=p_value,
        lags_used=lags_used,
        n_obs=n_obs,
        critical_values=dict(zip(("1%", "5%", "10%"), critical)),
        reject_unit_root=reject,
    )


def detect_period(y: ArrayLike, *, max_period: int | None = None) -> int | None:
    """Find the seasonal period from peaks in the autocorrelation.

    Returns the strongest period, or ``None`` when the series shows no
    repeating pattern. ``max_period`` caps the search; by default it
    goes up to half the series length. This is a heuristic: confirm the
    period before relying on it.
    """
    return _internal.detect_period(_series(y), max_period)


def ocsb(y: ArrayLike, period: int | None = None) -> OcsbResult:
    """OCSB test. The null hypothesis is a seasonal unit root, so
    ``seasonal_unit_root`` true means take a seasonal difference."""
    return OcsbResult(*_internal.ocsb(_series(y), resolve_period(y, period)))


# ---- Distances and clustering ---------------------------------------------


def _collection(series):
    """A 2-D array with one series per row, or a list of 1-D arrays."""
    if isinstance(series, np.ndarray) and series.dtype != object:
        if series.ndim != 2:
            raise ValueError(
                f"expected a 2-D array with one series per row, or a list of series; got shape {series.shape}"
            )
        return np.ascontiguousarray(series, dtype=np.float64)
    return [_series(s) for s in series]


def _labels(labels) -> np.ndarray:
    """Labels of any kind, renumbered 0, 1, 2, … in sorted order."""
    values = np.asarray(labels)
    if values.ndim != 1:
        raise ValueError(f"expected one label per series, got shape {values.shape}")
    return np.unique(values, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _square(dist) -> np.ndarray:
    values = np.ascontiguousarray(dist, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"expected a square distance matrix, got shape {values.shape}")
    return values


def euclidean(x, y) -> float:
    """Euclidean distance between two series of the same length."""
    return _internal.euclidean(_series(x), _series(y))


def dtw(x, y, *, window: int | None = None) -> float:
    """Dynamic time warping distance.

    DTW lines the two series up by stretching and squeezing time before
    comparing them, so the same shape a few steps late is close. The
    result is the square root of the summed squared differences along
    the best alignment, as in tslearn. The series may differ in length.

    ``window`` is the Sakoe-Chiba radius: point ``i`` of ``x`` may only
    match points ``i - window`` to ``i + window`` of ``y``. It keeps the
    alignment from pairing far-apart times and cuts the cost. ``None``
    allows any warping. When the lengths differ the band is slanted to
    run from corner to corner: for ``x`` longer than ``y`` by ``d``,
    point ``i`` may match ``i - d - window`` to ``i + window``, as in
    tslearn and dtaidistance.
    """
    return _internal.dtw(_series(x), _series(y), window)


def dtw_path(x, y, *, window: int | None = None) -> tuple[float, np.ndarray]:
    """DTW distance and the alignment behind it.

    The path is an integer array with one ``(i, j)`` row per matched
    pair, meaning ``x[i]`` is matched with ``y[j]``. It runs from
    ``(0, 0)`` to ``(len(x) - 1, len(y) - 1)``.
    """
    return _internal.dtw_path(_series(x), _series(y), window)


def soft_dtw(x, y, *, gamma: float = 1.0) -> float:
    """Soft-DTW (Cuturi and Blondel, 2017), a smooth version of squared
    DTW. Smaller ``gamma`` is closer to DTW squared. The value can be
    negative and is not zero for a series against itself. Use
    :func:`soft_dtw_divergence` when that matters."""
    return _internal.soft_dtw(_series(x), _series(y), gamma)


def soft_dtw_divergence(x, y, *, gamma: float = 1.0) -> float:
    """Soft-DTW with its self-similarity removed. Zero for equal series
    and positive otherwise."""
    return _internal.soft_dtw_divergence(_series(x), _series(y), gamma)


def sbd(x, y) -> float:
    """Shape-based distance (Paparrizos and Gravano, 2015).

    Slides one series along the other and keeps the best normalised
    cross-correlation. The result is between 0 and 2: 0 for the same
    shape at any shift and any positive scale. It does not remove a
    level offset, so standardise the series first unless the level
    matters. A series of all zeros is at distance 1 from anything.
    """
    return _internal.sbd_with_shift(_series(x), _series(y))[0]


def sbd_with_shift(x, y) -> tuple[float, int]:
    """:func:`sbd` and the shift that achieves it: move ``y`` right by
    that many steps (left when negative) to line it up with ``x``."""
    return _internal.sbd_with_shift(_series(x), _series(y))


def lb_keogh(x, y, window: int) -> float:
    """LB_Keogh, a cheap lower bound on :func:`dtw` with the same
    ``window``. The series must be the same length. In a
    nearest-neighbour search, skip any candidate whose bound already
    exceeds the best distance found."""
    return _internal.lb_keogh(_series(x), _series(y), window)


def pairwise_distances(series, metric: str = "dtw", *, window: int | None = None, gamma: float = 1.0) -> np.ndarray:
    """Distance between every pair of series, as an ``n × n`` array.

    ``series`` is a 2-D array with one series per row, or a list of
    1-D arrays that may differ in length. ``metric`` is ``"euclidean"``,
    ``"dtw"``, ``"soft_dtw"``, or ``"sbd"``. ``window`` applies to DTW
    and ``gamma`` to soft-DTW. Runs in parallel.

    Under soft-DTW the diagonal holds each series against itself, which
    is not zero.
    """
    return _internal.pairwise_distances(_collection(series), metric, window, gamma)


def cross_distances(a, b, metric: str = "dtw", *, window: int | None = None, gamma: float = 1.0) -> np.ndarray:
    """Distance from every series in ``a`` to every series in ``b``, as
    a ``len(a) × len(b)`` array. Options as in :func:`pairwise_distances`."""
    return _internal.cross_distances(_collection(a), _collection(b), metric, window, gamma)


def euclidean_barycenter(series) -> np.ndarray:
    """Pointwise mean of series of the same length."""
    return _internal.euclidean_barycenter(_collection(series))


def _start(init, weights):
    if weights is not None and init is None:
        raise ValueError("`weights` needs `init`, the series to start from")
    return (
        None if init is None else _series(init),
        None if weights is None else _series(weights),
    )


def dba(
    series,
    *,
    window: int | None = None,
    max_iter: int = 30,
    tol: float = 1e-5,
    init=None,
    weights=None,
) -> np.ndarray:
    """DTW barycenter averaging (Petitjean et al., 2011).

    The average of series that are out of step with each other. A
    pointwise mean smears their common shape flat. DBA aligns each
    series to the average by DTW and averages the aligned points, so the
    shape survives. The series may differ in length.

    By default the start, and so the length of the result, is the input
    closest to the rest. Pass ``init`` to choose it, and ``weights``
    (one per series) to count some series more than others. Stops after
    ``max_iter`` passes or once a pass improves the cost by less than
    ``tol``.
    """
    init, weights = _start(init, weights)
    return _internal.dba(_collection(series), window, max_iter, tol, init, weights)


def soft_dtw_barycenter(
    series,
    *,
    gamma: float = 1.0,
    max_iter: int = 30,
    tol: float = 1e-5,
    init=None,
    weights=None,
) -> np.ndarray:
    """The series with the smallest summed :func:`soft_dtw` to the
    inputs, found by L-BFGS. Small ``gamma`` behaves like :func:`dba`,
    larger values give a smoother average. ``init`` and ``weights`` work
    as in :func:`dba`."""
    init, weights = _start(init, weights)
    return _internal.soft_dtw_barycenter(_collection(series), gamma, max_iter, tol, init, weights)


def shape_extraction(series, *, reference=None) -> np.ndarray:
    """The averaging step of k-Shape.

    Standardises the series, shifts each to line up with ``reference``
    by its best cross-correlation, and returns the standardised series
    most correlated with all of them. Without ``reference`` the series
    are taken as already aligned. All must be the same length.
    """
    reference = None if reference is None else _series(reference)
    return _internal.shape_extraction(_collection(series), reference)


class _Clustering:
    """What every fitted clustering model holds."""

    def __init__(self, model):
        self._model = model
        #: The cluster of each input series, in ``0 .. k - 1``.
        self.labels: np.ndarray = model.labels()
        #: Sum over the series of the cost to their cluster's centre.
        #: Lower is tighter. Compare it between fits on the same data.
        self.inertia: float = model.inertia()
        #: Iterations run by the start that was kept.
        self.n_iter: int = model.n_iter()
        #: Whether that start settled before ``max_iter``.
        self.converged: bool = model.converged()

    @property
    def k(self) -> int:
        """Number of clusters."""
        return len(self._model.centers())

    def predict(self, series) -> np.ndarray:
        """The cluster of each new series: the one whose centre is
        nearest. Takes the same input as the fit."""
        return self._model.predict(_collection(series))

    def distances(self, series) -> np.ndarray:
        """Distance from each new series to each cluster's centre, one
        row per series and one column per cluster."""
        return self._model.distances(_collection(series))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(k={self.k}, inertia={self.inertia:.6g}, converged={self.converged})"


class KMeans(_Clustering):
    """A fitted k-means clustering, from :func:`kmeans`."""

    def __init__(self, model):
        super().__init__(model)
        #: One centroid per cluster. Under DTW and soft-DTW their
        #: lengths can differ when the inputs do. ``np.stack`` them when
        #: they agree.
        self.centroids: list[np.ndarray] = model.centers()


class KShape(_Clustering):
    """A fitted k-Shape clustering, from :func:`kshape`."""

    def __init__(self, model):
        super().__init__(model)
        #: One centroid per cluster, standardised to zero mean and unit
        #: variance.
        self.centroids: list[np.ndarray] = model.centers()


class KMedoids(_Clustering):
    """A fitted k-medoids clustering, from :func:`kmedoids`."""

    def __init__(self, model):
        super().__init__(model)
        #: A copy of each cluster's medoid series.
        self.medoids: list[np.ndarray] = model.centers()
        #: The position of each medoid in the input.
        self.medoid_indices: np.ndarray = model.medoid_indices()


@dataclass(frozen=True)
class KMedoidsAssignment:
    """k-medoids on a distance matrix, from :func:`kmedoids_precomputed`."""

    #: The cluster of each row.
    labels: np.ndarray
    #: The row of each cluster's medoid.
    medoids: np.ndarray
    #: Sum over the rows of the distance to their medoid.
    inertia: float
    #: Swaps made by the start that was kept.
    n_iter: int
    #: Whether that start reached a point where no swap helps.
    converged: bool


def kmeans(
    series,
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
) -> KMeans:
    """k-means clustering of time series.

    ``series`` is a 2-D array with one series per row, or a list of 1-D
    arrays. Starts from ``k`` seeds chosen by greedy k-means++ (each
    centre is the best of a few candidates), then alternates between
    assigning each series to its nearest centroid and averaging each
    cluster. It stops once an iteration lowers the inertia by less than
    ``tol``, relatively. Under ``"euclidean"`` it also stops when the
    labels repeat. Under ``"dtw"`` and ``"soft_dtw"`` it doesn't, since
    the centroids keep improving after the labels settle.

    - ``metric="euclidean"`` compares point by point and averages with
      the mean. Fast, and right when the series are aligned in time.
      They must all be the same length.
    - ``metric="dtw"`` compares by :func:`dtw` and averages with
      :func:`dba`. Use it for series that share a shape but are shifted
      or stretched. The series may differ in length. A ``window`` cuts
      the cost and often gives better clusters.
    - ``metric="soft_dtw"`` compares by :func:`soft_dtw` with smoothing
      ``gamma`` and averages with :func:`soft_dtw_barycenter`.

    ``n_init`` starts are run from seeds ``seed``, ``seed + 1``, … and
    the one with the lowest inertia is kept. The same seed gives the
    same result. ``barycenter_iter`` caps the averaging passes per
    iteration. For shapes that differ only by shift and scale,
    :func:`kshape` is faster.

    Raises ``ValueError`` when fewer than ``k`` of the series differ
    under the metric.
    """
    return KMeans(
        _internal.kmeans(
            _collection(series), k, metric, window, gamma, max_iter, n_init, tol, seed, barycenter_iter
        )
    )


def kshape(series, k: int, *, max_iter: int = 100, n_init: int = 1, seed: int = 0) -> KShape:
    """k-Shape clustering (Paparrizos and Gravano, 2015).

    Clusters by :func:`sbd`, which ignores shift and scale. Every series
    is standardised first. All must be the same length. Each comparison
    is an FFT, so it scales to long series. It does not handle
    stretching: for that use :func:`kmeans` with ``metric="dtw"``.
    ``n_init`` and ``seed`` work as in :func:`kmeans`, and so does the
    ``ValueError`` when fewer than ``k`` series differ in shape.
    """
    return KShape(_internal.kshape(_collection(series), k, max_iter, n_init, seed))


def kmedoids(
    series,
    k: int,
    *,
    metric: str = "dtw",
    window: int | None = None,
    gamma: float = 1.0,
    max_iter: int = 100,
    n_init: int = 1,
    seed: int = 0,
    init: str = "build",
) -> KMedoids:
    """k-medoids clustering by PAM.

    Each cluster's centre is one of the input series: the member with
    the smallest total distance to the rest. Any ``metric`` works
    (``"euclidean"``, ``"dtw"``, ``"soft_dtw"``, ``"sbd"``), the centres
    are real series, and outliers pull them less than they pull a mean.
    The cost is the full pairwise distance matrix, so memory grows with
    the square of the number of series.

    With ``init="build"`` the first start is PAM's deterministic BUILD
    step and further starts (``n_init > 1``) use greedy k-means++ seeds
    from ``seed``. With ``init="random"`` every start is ``k`` series
    drawn uniformly at random: faster on a large collection, but the
    result depends on ``seed`` and one start can end worse than BUILD
    would. Swaps are made eagerly, as in FasterPAM.
    """
    return KMedoids(
        _internal.kmedoids(_collection(series), k, metric, window, gamma, max_iter, n_init, seed, init)
    )


def kmedoids_precomputed(
    dist, k: int, *, max_iter: int = 100, n_init: int = 1, seed: int = 0, init: str = "build"
) -> KMedoidsAssignment:
    """k-medoids on a distance matrix you already have, such as one from
    :func:`pairwise_distances`. It must be square and symmetric, with
    finite, non-negative entries and zeros on the diagonal. ``init`` is
    ``"build"`` or ``"random"``, as in :func:`kmedoids`."""
    return KMedoidsAssignment(*_internal.kmedoids_precomputed(_square(dist), k, max_iter, n_init, seed, init))


def silhouette_samples(dist, labels) -> np.ndarray:
    """Silhouette of each series, from a square distance matrix and a
    label per row.

    Near 1 when a series sits well inside its cluster, near 0 on a
    boundary, negative when another cluster is closer. A series alone in
    its cluster scores 0. Needs at least two clusters. The matrix must
    have non-negative entries, so a raw soft-DTW matrix does not work.
    """
    return _internal.silhouette_samples(_square(dist), _labels(labels))


def silhouette_score(dist, labels) -> float:
    """Mean of :func:`silhouette_samples`. Higher is better. Fit several
    values of ``k`` and keep the one that scores highest."""
    return _internal.silhouette_score(_square(dist), _labels(labels))


def adjusted_rand_index(a, b) -> float:
    """Agreement between two labelings of the same series, corrected for
    chance. 1 means they agree up to renaming the clusters, and random
    labels score near 0. Labels can be any values that sort."""
    return _internal.adjusted_rand_index(_labels(a), _labels(b))


def anomaly_scores(
    y: ArrayLike, *, method: str = "hampel", window: int = 7, period: int | None = None
) -> np.ndarray:
    """Offline absolute deviations for hampel, zscore, mad, or robust stl residuals."""
    from gannet_ts._transforms import _apply

    period = resolve_period(y, period, optional=method != "stl")
    return _apply(y, _spec.anomaly(method, window, period))


def detect_anomalies(
    y: ArrayLike, *, method: str = "hampel", window: int = 7, period: int | None = None,
    threshold: float = 3.0,
) -> np.ndarray:
    """Boolean mask of scores strictly above the threshold."""
    return anomaly_scores(y, method=method, window=window, period=period) > _spec.anomaly_threshold(threshold)


def change_points(
    y: ArrayLike, *, penalty: float, min_size: int = 2, method: str = "pelt"
) -> np.ndarray:
    """Indices of mean shifts by PELT or binary segmentation, excluding the endpoint."""
    return np.asarray(_internal.change_points(_series(y), method, penalty, min_size), dtype=np.int64)


class _FeatureClassifier:
    _fit: _internal.FeatureClassifier

    def _encode(self, labels) -> list[int]:
        values = np.asarray(labels)
        if values.ndim != 1:
            raise ValueError("expected a one-dimensional label array")
        self.classes, codes = np.unique(values, return_inverse=True)
        return codes.reshape(-1).tolist()

    def predict_proba(self, series) -> np.ndarray:
        """Normalized scores in sorted classes order."""
        return self._fit.probabilities(_collection(series))

    def predict(self, series) -> np.ndarray:
        """Return one label per row, breaking ties in sorted order."""
        return self.classes[self.predict_proba(series).argmax(axis=1)]


class Catch22Classifier(_FeatureClassifier):
    """Random forest on Catch22 features. Undefined statistics become zero."""

    def __init__(self, series, labels, *, trees: int = 100, seed: int = 0):
        codes = self._encode(labels)
        self._fit = _internal.FeatureClassifier.forest(_collection(series), codes, trees, seed)


def catch22_classifier(series, labels, *, trees: int = 100, seed: int = 0) -> Catch22Classifier:
    """Fit a Catch22 random forest on possibly unequal-length series."""
    return Catch22Classifier(series, labels, trees=trees, seed=seed)


class MiniRocketClassifier(_FeatureClassifier):
    """Standardized MiniROCKET with ridge classification and uncalibrated softmax scores."""

    def __init__(self, series, labels, *, features: int = 10000, alpha: float = 1.0, seed: int = 0):
        codes = self._encode(labels)
        self._fit = _internal.FeatureClassifier.rocket(
            _collection(series), codes, features, alpha, seed
        )


def minirocket_classifier(
    series, labels, *, features: int = 10000, alpha: float = 1.0, seed: int = 0
) -> MiniRocketClassifier:
    """Fit a MiniROCKET ridge classifier on equal-length rows of at least nine values."""
    return MiniRocketClassifier(series, labels, features=features, alpha=alpha, seed=seed)


class DtwKnn:
    """A fitted DTW classifier. Probability columns follow sorted classes."""

    def __init__(self, series, labels, *, k: int = 1, window: int | None = None, weights: str = "uniform"):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be uniform or distance")
        values = np.asarray(labels)
        if values.ndim != 1:
            raise ValueError("expected a one-dimensional label array")
        self.classes, codes = np.unique(values, return_inverse=True)
        data = _collection(series)
        self._options = dict(labels=codes.reshape(-1).tolist(), k=k, window=window, weighted=weights=="distance")
        self._fit = _internal.DtwClassifier(data, **self._options)
        self._train = [row.copy() for row in data]

    def predict_proba(self, series) -> np.ndarray:
        """Normalized class votes for each query series."""
        return self._fit.probabilities(_collection(series))

    def predict(self, series) -> np.ndarray:
        """Class labels with ties resolved in sorted class order."""
        return self.classes[self.predict_proba(series).argmax(axis=1)]


def dtw_knn(series, labels, *, k: int = 1, window: int | None = None, weights: str = "uniform") -> DtwKnn:
    """Fit DTW nearest neighbors on a matrix or a collection of unequal-length series."""
    return DtwKnn(series, labels, k=k, window=window, weights=weights)


def auto_ets_forecast(y: ArrayLike, steps: int, *, period: int | None = None, level: float = 95.) -> Forecast:
    """Select an exponential smoothing model by AICc and forecast."""
    return forecast(y, steps, "auto_ets", period=period, level=level)


def direct_forecast(y: ArrayLike, steps: int, *, lags: Iterable[int], ridge: float = 0., level: float = 95.) -> Forecast:
    """Fit separate lag regressions using all available origins for each lead."""
    return forecast(y, steps, "direct", horizon=steps, lags=lags, ridge=ridge, level=level)


def multi_output_forecast(y: ArrayLike, steps: int, *, lags: Iterable[int], ridge: float = 0., level: float = 95.) -> Forecast:
    """Fit a matrix of future targets on a shared set of observed lag rows."""
    return forecast(y, steps, "multi_output", horizon=steps, lags=lags, ridge=ridge, level=level)


class DtwKnnRegressor:
    """Predict one continuous target per univariate series, including unequal lengths."""

    def __init__(self, series, targets, *, k=1, window=None, weights="uniform"):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be uniform or distance")
        rows = _collection(series)
        self._options = dict(targets=_series(targets).tolist(), k=k, window=window, weighted=weights == "distance")
        self._fit = _internal.DtwRegressor(rows, **self._options)
        self._train = [row.copy() for row in rows]

    def predict(self, series) -> np.ndarray:
        """Return the weighted mean target of the k closest training rows."""
        return self._fit.predict(_collection(series))


def dtw_knn_regression(series, targets, *, k=1, window=None, weights="uniform") -> DtwKnnRegressor:
    """Fit a DTW regressor with uniform or inverse-distance weights."""
    return DtwKnnRegressor(series, targets, k=k, window=window, weights=weights)


class CatchWorkspace:
    """Reuse the native catch22 workspace across one-dimensional series."""

    def __init__(self) -> None:
        self._workspace = _internal.CatchWorkspace()

    def compute(self, y: ArrayLike, extended: bool = False, parallel: bool = False) -> np.ndarray:
        """Compute catch22 or, with extended=True, catch24."""
        return self._workspace.compute(_series(y), extended, parallel)

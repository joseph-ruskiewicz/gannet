"""Fast time-series analysis, backed by the gannet Rust crate.

The functions here take any one-dimensional sequence of numbers (a
list, a NumPy array, a pandas or Polars column) and return plain Python
objects holding NumPy arrays.

For Polars expressions that run inside ``group_by`` and lazy queries,
see :mod:`gannet_ts.polars`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from gannet_ts import _internal
from gannet_ts._common import Decomposition, Forecast, _flat, _matrix, _series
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

__version__: str = _internal.__version__

__all__ = [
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
        #: ``trend``, ``season_1``, ``sin_1``, ``cos_1``, ``exog_0``.
        self.terms: list[str] = model.terms()

    @property
    def intercept(self) -> float:
        return self.regression.intercept

    @property
    def coefficients(self) -> dict[str, float]:
        """Each coefficient by term name."""
        return dict(zip(self.terms, self.regression.coefficients.tolist()))

    def forecast(
        self,
        steps: int | None = None,
        *,
        exog_future: ArrayLike | None = None,
        level: float = 95.0,
    ) -> Forecast:
        """Forecast ``steps`` ahead, feeding each prediction back in as
        the next step's lag.

        A model fitted with ``exog`` needs ``exog_future``, the same
        columns for the forecast period. Its row count is the number of
        steps.
        """
        n_exog = self._model.n_exog()
        if n_exog == 0:
            if exog_future is not None:
                raise ValueError("the model was fitted without `exog`")
            if steps is None:
                raise ValueError("`steps` is required")
            future = np.empty((0, 0))
        else:
            if exog_future is None:
                raise ValueError("the model was fitted with `exog`, so it needs `exog_future`")
            future = _matrix(exog_future, n_exog)
            if steps is not None and steps != future.shape[0]:
                raise ValueError(f"steps is {steps} but exog_future has {future.shape[0]} rows")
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

    ``exog`` holds outside regressors, one row per observation.
    Forecasting then needs their future values.
    """
    y = _series(y)
    terms = _lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    past = np.empty((0, 0)) if exog is None else _matrix(exog)
    if exog is not None and past.shape[0] != len(y):
        raise ValueError(f"exog has {past.shape[0]} rows but y has {len(y)} values")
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
    return LagRegression(model, len(y))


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
    exog: ArrayLike | None = None,
    exog_future: ArrayLike | None = None,
    level: float = 95.0,
) -> Forecast:
    """Fit :func:`lag_regression` and forecast in one call. The options
    are the same. ``exog`` and ``exog_future`` go together."""
    if (exog is None) != (exog_future is None):
        raise ValueError("`exog` and `exog_future` go together")
    if exog is None and steps is None:
        raise ValueError("`steps` is required without `exog_future`")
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
        exog=exog,
    )
    return model.forecast(steps, exog_future=exog_future, level=level)


def auto_arima_forecast(
    y: ArrayLike, steps: int, *, period: int = 0, level: float = 95.0
) -> Forecast:
    """Pick an ARIMA model by stepwise search and forecast ``steps`` ahead.

    ``period`` is the length of the seasonal cycle (12 for monthly data
    with a yearly pattern). Leave it at 0 for a non-seasonal model.
    ``level`` is the coverage of the prediction interval, in percent.
    """
    return Forecast(*_internal.auto_arima_forecast(_series(y), period, steps, level))


def seasonal_naive_forecast(
    y: ArrayLike, steps: int, *, period: int, level: float = 95.0
) -> Forecast:
    """Forecast by repeating the last season. The baseline to beat."""
    return Forecast(*_internal.seasonal_naive_forecast(_series(y), period, steps, level))


def stl(y: ArrayLike, period: int) -> Decomposition:
    """STL decomposition into trend, seasonal, and residual."""
    return Decomposition(*_internal.stl(_series(y), period))


def adf(y: ArrayLike) -> AdfResult:
    """Augmented Dickey-Fuller test. The null hypothesis is a unit root."""
    statistic, p_value, lags_used, n_obs, critical, reject = _internal.adf(_series(y))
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


def ocsb(y: ArrayLike, period: int) -> OcsbResult:
    """OCSB test. The null hypothesis is a seasonal unit root, so
    ``seasonal_unit_root`` true means take a seasonal difference."""
    return OcsbResult(*_internal.ocsb(_series(y), period))

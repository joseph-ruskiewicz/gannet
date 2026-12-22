"""Autocorrelation, decomposition, statistical tests, and features."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from ._calendar import resolve_period
from numpy.typing import ArrayLike

from gannet_ts import _internal, _spec
from gannet_ts._common import Array, Decomposition, _flat, _matrix, _predictors, _series


def _run(name: str, y: ArrayLike, **fields: Any) -> dict[str, Any]:
    return _internal.run_test(json.dumps(_spec.test(name, **fields)), _series(y))


def _run2(name: str, y: ArrayLike, x: ArrayLike, **fields: Any) -> dict[str, Any]:
    y, x = _series(y), _series(x)
    if len(x) != len(y):
        raise ValueError(f"the series differ in length: {len(y)} and {len(x)}")
    return _internal.run_test(json.dumps(_spec.test(name, **fields)), y, x, 1)


def _critical(fields: dict[str, Any]) -> dict[str, float]:
    return {
        "1%": fields.pop("critical_1pct"),
        "5%": fields.pop("critical_5pct"),
        "10%": fields.pop("critical_10pct"),
    }


# ---- correlation -----------------------------------------------------------


def acf(y: ArrayLike, nlags: int | None = None) -> Array:
    """Autocorrelation at lags ``0..nlags``, so ``nlags + 1`` values
    starting with 1. Matches statsmodels' ``acf``.

    ``nlags`` defaults to ``min(10 * log10(n), n - 1)``, as in
    statsmodels.
    """
    return _run("acf", y, lags=nlags)["value"]


def pacf(y: ArrayLike, nlags: int | None = None) -> Array:
    """Partial autocorrelation at lags ``0..nlags``, by the
    Durbin-Levinson recursion. Matches R's ``pacf`` and statsmodels'
    ``pacf(method="ldbiased")``."""
    return _run("pacf", y, lags=nlags)["value"]


def ccf(x: ArrayLike, y: ArrayLike, nlags: int | None = None) -> Array:
    """Cross-correlation of ``x[t + k]`` with ``y[t]`` at lags
    ``k = 0..nlags``. Matches statsmodels' ``ccf(x, y,
    adjusted=False)``. For negative lags, swap the arguments."""
    return _run2("ccf", x, y, lags=nlags)["value"]


def acovf(y: ArrayLike, nlags: int | None = None) -> Array:
    """Autocovariance at lags ``0..nlags``, dividing by ``n`` at every
    lag. Matches statsmodels' ``acovf``. ``nlags`` defaults as in
    :func:`acf`."""
    return _run("acovf", y, lags=nlags)["value"]


def acf_confint(y: ArrayLike, nlags: int | None = None, *, alpha: float = 0.05) -> Array:
    """Confidence band for :func:`acf` by Bartlett's formula.

    Returns ``nlags + 1`` rows of ``(lower, upper)``, matching the
    second value of statsmodels' ``acf(y, alpha=alpha)``. ``alpha`` is
    one minus the coverage: 0.05 for a 95% band. Lag 0 is ``(1, 1)``.
    """
    band = _run("acf_confint", y, lags=nlags, alpha=float(alpha))
    return np.column_stack([band["lower"], band["upper"]])


# ---- spectra ---------------------------------------------------------------


class Spectrum(NamedTuple):
    """A one-sided power spectral density. Unpacks as ``freqs,
    power``."""

    #: Frequency of each bin, from 0 to ``fs / 2``.
    freqs: np.ndarray
    #: Power density at each frequency.
    power: np.ndarray


def periodogram(y: ArrayLike, *, fs: float = 1.0) -> Spectrum:
    """The periodogram: power at each frequency from one transform of
    the whole series, with the mean removed. Matches
    ``scipy.signal.periodogram``.

    ``fs`` is the number of samples per unit of time. At 1 the
    frequencies are in cycles per observation, so a peak at 1/12 is a
    12-step cycle. For a smoother estimate, use :func:`welch`.
    """
    return Spectrum(**_run("periodogram", y, fs=float(fs)))


def welch(
    y: ArrayLike,
    *,
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int | None = None,
    window: str = "hann",
    detrend: str = "constant",
) -> Spectrum:
    """Welch's power spectral density: the average periodogram of
    overlapping segments. Matches ``scipy.signal.welch``.

    Longer segments (``nperseg``) separate nearby frequencies better
    and leave fewer segments to average. ``noverlap`` defaults to half
    a segment. ``window`` is ``"hann"``, ``"hamming"``, ``"blackman"``,
    or ``"boxcar"``. ``detrend`` is ``"constant"`` (remove each
    segment's mean), ``"linear"``, or ``"none"``.
    """
    return Spectrum(
        **_run(
            "welch",
            y,
            fs=float(fs),
            nperseg=int(nperseg),
            noverlap=noverlap,
            window=window,
            detrend=detrend,
        )
    )


# ---- decomposition ---------------------------------------------------------


@dataclass(frozen=True)
class MstlDecomposition:
    """Trend, one seasonal part per period, and residual."""

    trend: np.ndarray
    #: The seasonal periods, ascending.
    periods: tuple[int, ...]
    #: One row per period, in the order of ``periods``.
    seasonal: np.ndarray
    residual: np.ndarray


def seasonal_decompose(y: ArrayLike, period: int | None = None, *, mode: str = "additive", missing: str = "error") -> Decomposition:
    """Classical decomposition by moving averages. Matches statsmodels'
    ``seasonal_decompose``.

    The trend and the residual are NaN for the first and last
    ``period // 2`` values, where the moving average has no full
    window. ``mode`` is ``"additive"`` or ``"multiplicative"``.
    """
    return Decomposition(*_internal.seasonal_decompose(_series(y), resolve_period(y, period, cycles=2), mode, missing))


def mstl(
    y: ArrayLike,
    periods: list[int] | tuple[int, ...],
    *,
    windows: list[int] | tuple[int, ...] | None = None,
    iterations: int = 2,
    robust: bool = False,
    mode: str = "additive",
) -> MstlDecomposition:
    """MSTL: STL for a series with several seasonal periods, such as
    hourly data with daily and weekly cycles (``periods=[24, 168]``).

    ``windows`` sets the STL seasonal window for each period, in the
    order given. Each is odd and at least 7. ``iterations`` is how many
    times the periods are cycled through.
    """
    spec = _spec.mstl(periods, windows, iterations, robust, mode)
    trend, found, seasonal, residual = _internal.mstl(_series(y), json.dumps(spec))
    return MstlDecomposition(
        trend, tuple(found), seasonal.reshape(len(found), len(trend)), residual
    )


# ---- stationarity ----------------------------------------------------------


@dataclass(frozen=True)
class KpssResult:
    """Result of a KPSS test. The null hypothesis is stationarity."""

    statistic: float
    #: Interpolated from a table, so it stays within 0.01 and 0.10.
    p_value: float
    lags_used: int
    critical_5pct: float
    #: True when stationarity is rejected at the 5% level: difference
    #: the series.
    reject_stationarity: bool


@dataclass(frozen=True)
class PhillipsPerronResult:
    """Result of a Phillips-Perron test. The null hypothesis is a unit
    root."""

    statistic: float
    p_value: float
    #: Truncation lag of the long-run variance.
    lags_used: int
    n_obs: int
    #: Critical values at the 1%, 5%, and 10% levels.
    critical_values: dict[str, float]
    reject_unit_root: bool


@dataclass(frozen=True)
class ZivotAndrewsResult:
    """Result of a Zivot-Andrews test: a unit root against stationarity
    around one structural break."""

    statistic: float
    p_value: float
    lags_used: int
    #: Index of the last observation before the break.
    break_index: int
    critical_values: dict[str, float]
    reject_unit_root: bool


def kpss(y: ArrayLike, *, regression: str = "c") -> KpssResult:
    """KPSS test. The null hypothesis is that the series is stationary
    around a constant (``regression="c"``) or a trend (``"ct"``)."""
    return KpssResult(**_run("kpss", y, regression=regression))


def phillips_perron(
    y: ArrayLike, *, regression: str = "c", lags: int | None = None
) -> PhillipsPerronResult:
    """Phillips-Perron unit-root test. Like ADF, with a correction for
    autocorrelation in place of lagged differences.

    ``regression`` is ``"n"`` (no constant), ``"c"`` (constant), or
    ``"ct"`` (constant and trend). ``lags`` is the truncation lag of
    the long-run variance.
    """
    fields = _run("phillips_perron", y, regression=regression, lags=lags)
    return PhillipsPerronResult(critical_values=_critical(fields), **fields)


def zivot_andrews(
    y: ArrayLike,
    *,
    regression: str = "c",
    trim: float = 0.15,
    max_lag: int | None = None,
    lag_selection: str = "aic",
) -> ZivotAndrewsResult:
    """Zivot-Andrews test: a unit root against a series that is
    stationary apart from one break at an unknown date.

    ``regression`` says what breaks: the level (``"c"``), the trend
    (``"t"``), or both (``"ct"``). ``trim`` is the share of each end
    left out of the break search. ``lag_selection`` is ``"aic"``,
    ``"bic"``, or ``"fixed"`` (use ``max_lag`` as given).
    """
    fields = _run(
        "zivot_andrews",
        y,
        regression=regression,
        trim=float(trim),
        max_lag=max_lag,
        lag_selection=lag_selection,
    )
    return ZivotAndrewsResult(critical_values=_critical(fields), **fields)


def ndiffs(y: ArrayLike, *, max_d: int = 2) -> int:
    """How many times to difference the series: repeat KPSS until it
    stops rejecting stationarity, up to ``max_d``."""
    return _run("ndiffs", y, max_d=int(max_d))["value"]


def nsdiffs(y: ArrayLike, period: int | None = None, *, max_d: int = 1, test: str = "strength") -> int:
    """How many seasonal differences to take, up to ``max_d``.

    ``test`` is ``"strength"`` (difference while the seasonal strength
    is above 0.64), ``"ocsb"``, or ``"ch"`` (Canova-Hansen), as in R's
    ``nsdiffs``.
    """
    return _run("nsdiffs", y, period=resolve_period(y, period), max_d=int(max_d), method=test)["value"]


# ---- residual checks -------------------------------------------------------


@dataclass(frozen=True)
class LjungBoxResult:
    """Result of a Ljung-Box test. The null hypothesis is no
    autocorrelation up to the lag tested."""

    statistic: float
    p_value: float
    df: int


@dataclass(frozen=True)
class NormalityResult:
    """Result of a normality test. The null hypothesis is that the data
    are normal."""

    statistic: float
    p_value: float
    #: True when normality is rejected at the 5% level.
    reject_normality: bool


@dataclass(frozen=True)
class ArchLmResult:
    """Result of Engle's ARCH-LM test. The null hypothesis is a
    constant variance."""

    statistic: float
    p_value: float
    df: int
    #: True when a constant variance is rejected at the 5% level.
    reject_homoskedasticity: bool


def ljung_box(residuals: ArrayLike, lags: int, *, fitted_params: int = 0) -> LjungBoxResult:
    """Ljung-Box test for autocorrelation left in residuals.

    ``fitted_params`` is the number of ARMA coefficients in the model
    the residuals came from (``p + q``). It comes off the degrees of
    freedom.
    """
    return LjungBoxResult(
        **_run("ljung_box", residuals, lags=int(lags), fitted_params=int(fitted_params))
    )


def jarque_bera(x: ArrayLike) -> NormalityResult:
    """Jarque-Bera normality test, from skewness and kurtosis."""
    return NormalityResult(**_run("jarque_bera", x))


def shapiro_wilk(x: ArrayLike) -> NormalityResult:
    """Shapiro-Wilk normality test. The strongest of the three on small
    samples."""
    return NormalityResult(**_run("shapiro_wilk", x))


def lilliefors(x: ArrayLike) -> NormalityResult:
    """Lilliefors normality test: Kolmogorov-Smirnov with the mean and
    variance estimated from the data."""
    return NormalityResult(**_run("lilliefors", x))


def kolmogorov_smirnov(x: ArrayLike, *, mean: float = 0.0, std: float = 1.0) -> NormalityResult:
    """Kolmogorov-Smirnov test against a normal distribution with a
    known ``mean`` and ``std``. Matches ``scipy.stats.kstest(x, "norm",
    args=(mean, std))``.

    The mean and the standard deviation must come from outside the
    data. If you estimated them from ``x``, use :func:`lilliefors`,
    which corrects for that.
    """
    return NormalityResult(**_run("kolmogorov_smirnov", x, mean=float(mean), std_dev=float(std)))


@dataclass(frozen=True)
class HeteroskedasticityResult:
    """Result of a Breusch-Pagan or White test. The null hypothesis is
    a constant variance."""

    statistic: float
    p_value: float
    df: int
    #: True when a constant variance is rejected at the 5% level.
    reject_homoskedasticity: bool


def _against(name: str, residuals: ArrayLike, predictors: ArrayLike, **fields: Any) -> dict[str, Any]:
    residuals, predictors = _series(residuals), _matrix(predictors)
    if predictors.shape[0] != len(residuals):
        raise ValueError(f"predictors has {predictors.shape[0]} rows but there are {len(residuals)} residuals")
    spec = _spec.test(name, n_series=predictors.shape[1] + 1, **fields)
    return _internal.run_test(json.dumps(spec), residuals, _flat(predictors), predictors.shape[1])


def breusch_pagan(
    residuals: ArrayLike, predictors: ArrayLike | None = None, *,
    form: str = "koenker", exog: ArrayLike | None = None,
) -> HeteroskedasticityResult:
    """Breusch-Pagan test: does the variance of the residuals move with
    the regressors?

    ``predictors`` holds the regressors, one per column, without a constant.
    ``form`` is ``"koenker"`` (the studentized version, the default in
    statsmodels' ``het_breuschpagan`` and R's ``bptest``) or
    ``"original"``, which is right only for normal errors.
    """
    predictors = _predictors(predictors, exog)
    if predictors is None:
        raise TypeError("predictors is required")
    return HeteroskedasticityResult(**_against("breusch_pagan", residuals, predictors, form=form))


def white(
    residuals: ArrayLike, predictors: ArrayLike | None = None, *, exog: ArrayLike | None = None
) -> HeteroskedasticityResult:
    """White's test for heteroskedasticity. Like :func:`breusch_pagan`,
    with the squares and cross-products of the regressors added, so it
    also catches a variance that depends on them in a curved way.
    Matches statsmodels' ``het_white``."""
    predictors = _predictors(predictors, exog)
    if predictors is None:
        raise TypeError("predictors is required")
    return HeteroskedasticityResult(**_against("white", residuals, predictors))


def arch_lm(residuals: ArrayLike, *, lags: int | None = None) -> ArchLmResult:
    """Engle's ARCH-LM test for a variance that clusters over time.
    ``lags`` defaults to ``min(10, n // 5)``."""
    return ArchLmResult(**_run("arch_lm", residuals, lags=lags))


# ---- seasonality -----------------------------------------------------------


@dataclass(frozen=True)
class SeasonalityResult:
    """Result of a seasonality test. The null hypothesis is no
    seasonality."""

    statistic: float
    p_value: float
    df: int
    #: True when "no seasonality" is rejected at the 5% level.
    seasonal: bool


@dataclass(frozen=True)
class CanovaHansenResult:
    """Result of a Canova-Hansen test. The null hypothesis is a stable
    seasonal pattern."""

    statistic: float
    critical_5pct: float
    #: True when a stable pattern is rejected at the 5% level: take a
    #: seasonal difference.
    reject_stable_seasonality: bool


@dataclass(frozen=True)
class PeriodCandidate:
    """A seasonal period found by :func:`find_periods`."""

    period: int
    #: Autocorrelation of the detrended series at that lag.
    acf: float


def seasonal_strength(y: ArrayLike, period: int | None = None) -> float:
    """How much of the detrended variance the seasonal pattern
    explains, from 0 to 1. Above 0.64 is the usual cue to take a
    seasonal difference."""
    return _run("seasonal_strength", y, period=resolve_period(y, period))["value"]


def qs_test(y: ArrayLike, period: int | None = None) -> SeasonalityResult:
    """QS test: autocorrelation at the first two seasonal lags."""
    return SeasonalityResult(**_run("qs_test", y, period=resolve_period(y, period)))


def friedman_test(y: ArrayLike, period: int | None = None) -> SeasonalityResult:
    """Friedman test: do the ranks within each cycle depend on the
    phase?"""
    return SeasonalityResult(**_run("friedman_test", y, period=resolve_period(y, period)))


def kruskal_wallis_test(y: ArrayLike, period: int | None = None) -> SeasonalityResult:
    """Kruskal-Wallis test: do the phases of the cycle differ in
    level?"""
    return SeasonalityResult(**_run("kruskal_wallis_test", y, period=resolve_period(y, period)))


def canova_hansen(y: ArrayLike, period: int | None = None) -> CanovaHansenResult:
    """Canova-Hansen test for a seasonal pattern that drifts over
    time."""
    return CanovaHansenResult(**_run("canova_hansen", y, period=resolve_period(y, period)))


def find_periods(y: ArrayLike, *, max_period: int | None = None) -> list[PeriodCandidate]:
    """Every seasonal period the autocorrelation shows, strongest
    first. :func:`detect_period` returns the first of them. The list is
    empty when nothing repeats."""
    found = _run("find_periods", y, max_period=max_period)
    return [PeriodCandidate(p, a) for p, a in zip(found["periods"], found["acf"].tolist())]


# ---- relations between series ----------------------------------------------


@dataclass(frozen=True)
class GrangerResult:
    """Result of a Granger causality test. The null hypothesis is that
    ``x`` does not help predict ``y``."""

    f_statistic: float
    f_p_value: float
    df_num: int
    df_denom: int
    chi2_statistic: float
    chi2_p_value: float
    lr_statistic: float
    lr_p_value: float
    #: True when the F test rejects at the 5% level.
    causes: bool


@dataclass(frozen=True)
class CointegrationResult:
    """Result of an Engle-Granger test. The null hypothesis is no
    cointegration."""

    statistic: float
    p_value: float
    lags_used: int
    #: Critical values at the 1%, 5%, and 10% levels.
    critical_values: dict[str, float]
    #: True when "no cointegration" is rejected at the 5% level.
    cointegrated: bool


def granger_causality(y: ArrayLike, x: ArrayLike, lags: int) -> GrangerResult:
    """Does the past of ``x`` help predict ``y`` beyond ``y``'s own
    past? Matches statsmodels' ``grangercausalitytests`` on ``[y, x]``.
    Both series should be stationary."""
    return GrangerResult(**_run2("granger_causality", y, x, lags=int(lags)))


def engle_granger(
    y: ArrayLike,
    x: ArrayLike,
    *,
    trend: str = "c",
    max_lag: int | None = None,
    lag_selection: str = "aic",
) -> CointegrationResult:
    """Engle-Granger two-step cointegration test. Matches statsmodels'
    ``coint(y, x)``.

    ``x`` is one series or a matrix of up to five columns. ``trend`` is
    the deterministic part of the cointegrating regression: ``"n"``,
    ``"c"``, or ``"ct"``.
    """
    y, x = _series(y), _matrix(x)
    if x.shape[0] != len(y):
        raise ValueError(f"x has {x.shape[0]} rows but y has {len(y)} values")
    spec = _spec.test(
        "engle_granger",
        regression=trend,
        max_lag=max_lag,
        lag_selection=lag_selection,
        n_series=x.shape[1] + 1,
    )
    fields = _internal.run_test(json.dumps(spec), y, _flat(x), x.shape[1])
    return CointegrationResult(critical_values=_critical(fields), **fields)


@dataclass(frozen=True)
class JohansenResult:
    """Result of a Johansen cointegration test on ``k`` series."""

    #: The number of cointegrating relationships, by the trace test at
    #: the 95% level.
    rank: int
    #: Eigenvalues, largest first.
    eigenvalues: np.ndarray
    #: Entry ``r`` tests "at most ``r`` relationships".
    trace_statistics: np.ndarray
    #: One row per statistic, with the 90%, 95%, and 99% values.
    trace_critical_values: np.ndarray
    #: Entry ``r`` tests "exactly ``r``" against "exactly ``r + 1``".
    max_eigen_statistics: np.ndarray
    max_eigen_critical_values: np.ndarray
    #: One row per eigenvalue. The first ``rank`` rows are the
    #: cointegrating vectors.
    eigenvectors: np.ndarray


def johansen(series: ArrayLike, *, trend: str = "c", lags: int = 1) -> JohansenResult:
    """Johansen's test for cointegration among several series. Matches
    statsmodels' ``coint_johansen``.

    ``series`` has one column per series, 2 to 12 of them. ``lags`` is
    the number of lagged differences in the model. ``trend`` is ``"n"``
    (nothing), ``"c"`` (a constant, the usual choice), or ``"ct"`` (a
    constant and a trend).

    A ``rank`` of 0 means no cointegration. A rank of ``k`` means the
    series were stationary to begin with.
    """
    columns = _matrix(series)
    k = columns.shape[1]
    spec = _spec.test("johansen", regression=trend, lags=int(lags), n_series=k)
    flat = _flat(columns)
    n = columns.shape[0]
    f = _internal.run_test(json.dumps(spec), flat[:n], flat[n:], k - 1)

    def table(prefix: str) -> np.ndarray:
        return np.column_stack([f[f"{prefix}_critical_{level}pct"] for level in (90, 95, 99)])

    return JohansenResult(
        rank=f["rank"],
        eigenvalues=f["eigenvalues"],
        trace_statistics=f["trace_statistics"],
        trace_critical_values=table("trace"),
        max_eigen_statistics=f["max_eigen_statistics"],
        max_eigen_critical_values=table("max_eigen"),
        eigenvectors=f["eigenvectors"].reshape(k, k),
    )


# ---- features --------------------------------------------------------------

#: The catch22 feature names, in the order of the values.
CATCH22_NAMES: tuple[str, ...] = tuple(_internal.catch_names(False, False))
#: The catch24 feature names: catch22 plus the mean and the standard
#: deviation.
CATCH24_NAMES: tuple[str, ...] = tuple(_internal.catch_names(True, False))


def _names(features: Iterable[str] | None) -> list[str] | None:
    return None if features is None else [str(name) for name in features]


def catch22(
    y: ArrayLike, *, short_names: bool = False, features: Iterable[str] | None = None
) -> dict[str, float]:
    """The 22 canonical time-series features of Lubba et al. (2019), by
    name in catch22 v1.0 order. Set ``short_names`` for the short names.
    Undefined features of finite inputs use the v1.0 default masks.
    Empty series or any non-finite observation give all NaNs.

    ``features`` computes only the ones named, by long or short name,
    and skips the work the others need. The names of the two catch24
    extras are accepted too.
    """
    return _run("catch22", y, short_names=bool(short_names), features=_names(features))


def catch24(y: ArrayLike, *, short_names: bool = False) -> dict[str, float]:
    """catch22 plus the mean and the standard deviation of the series."""
    return _run("catch24", y, short_names=bool(short_names))


def catch22_batch(
    x: ArrayLike, *, catch24: bool = False, features: Iterable[str] | None = None
) -> Array:
    """catch22 for many series at once, in parallel.

    ``x`` has one series per row. The result has one row per series and
    one column per feature, in the order of ``CATCH22_NAMES`` (or
    ``CATCH24_NAMES`` with ``catch24=True``).

    ``features`` computes only the ones named, by long or short name,
    with one column each in the order given.
    """
    rows = np.ascontiguousarray(x, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError(f"expected a two-dimensional matrix, got shape {rows.shape}")
    names = _names(features)
    flat = _internal.catch_batch(rows, bool(catch24), names)
    columns = len(names) if names is not None else 24 if catch24 else 22
    return flat.reshape(rows.shape[0], columns)


__all__ = [
    "CATCH22_NAMES",
    "CATCH24_NAMES",
    "ArchLmResult",
    "CanovaHansenResult",
    "CointegrationResult",
    "GrangerResult",
    "HeteroskedasticityResult",
    "JohansenResult",
    "KpssResult",
    "LjungBoxResult",
    "MstlDecomposition",
    "NormalityResult",
    "PeriodCandidate",
    "PhillipsPerronResult",
    "SeasonalityResult",
    "Spectrum",
    "ZivotAndrewsResult",
    "acf",
    "acf_confint",
    "acovf",
    "arch_lm",
    "breusch_pagan",
    "canova_hansen",
    "catch22",
    "catch22_batch",
    "catch24",
    "ccf",
    "engle_granger",
    "find_periods",
    "friedman_test",
    "granger_causality",
    "jarque_bera",
    "johansen",
    "kolmogorov_smirnov",
    "kpss",
    "kruskal_wallis_test",
    "lilliefors",
    "ljung_box",
    "mstl",
    "ndiffs",
    "nsdiffs",
    "pacf",
    "periodogram",
    "phillips_perron",
    "qs_test",
    "seasonal_decompose",
    "seasonal_strength",
    "shapiro_wilk",
    "welch",
    "white",
    "zivot_andrews",
]

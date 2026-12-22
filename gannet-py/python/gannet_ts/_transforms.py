"""Transforms: scaling, power transforms, differencing, gap filling,
smoothing, and removing a trend or a seasonal pattern.

Each comes as a function, which computes what it needs from the series
it is given, and most also as a class with ``fit``, ``transform``, and
``inverse_transform``, which learns from one series and applies to
others.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

import numpy as np
from ._calendar import resolve_period
from numpy.typing import ArrayLike

from gannet_ts import _internal, _spec
from gannet_ts._common import Array, _series

_T = TypeVar("_T", bound="_FittedTransform")


def _apply(y: ArrayLike, spec: _spec.Spec) -> Array:
    return _internal.transform(_series(y), json.dumps(spec))[0]


# ---- scaling ---------------------------------------------------------------


def center(y: ArrayLike) -> Array:
    """Subtract the mean. NaN values are skipped and stay NaN."""
    return _apply(y, _spec.transform("center"))


def standardize(y: ArrayLike) -> Array:
    """Subtract the mean and divide by the sample standard deviation
    (``ddof=1``). A constant series comes back as zeros."""
    return _apply(y, _spec.transform("standardize"))


def min_max_scale(y: ArrayLike) -> Array:
    """Rescale to ``[0, 1]``: ``(y - min) / (max - min)``."""
    return _apply(y, _spec.transform("min_max_scale"))


def robust_scale(y: ArrayLike) -> Array:
    """Subtract the median and divide by the interquartile range.
    Outliers barely move either one."""
    return _apply(y, _spec.transform("robust_scale"))


def quantile_transform(y: ArrayLike, *, output: str = "uniform") -> Array:
    """Map a series onto a uniform (``[0, 1]``) or a normal
    distribution by its own quantiles. ``output`` is ``"uniform"`` or
    ``"normal"``."""
    return _apply(y, _spec.transform("quantile_transform", output=output))


# ---- power transforms ------------------------------------------------------


def box_cox(y: ArrayLike, lmbda: float | str = "mle", *, period: int | None = None) -> tuple[Array, float]:
    """Box-Cox transform of a strictly positive series.

    Returns ``(transformed, lmbda)``. ``lmbda`` is a number to use as
    given, or an estimator: ``"mle"`` (scipy's default), ``"pearsonr"``,
    or ``"guerrero"``, which needs the seasonal ``period`` and is the
    usual choice before forecasting. Pass the returned ``lmbda`` to
    :func:`inv_box_cox` to go back.
    """
    period = resolve_period(y, period, optional=True)
    return _internal.transform(_series(y), json.dumps(_spec.power("box_cox", lmbda, period)))


def inv_box_cox(z: ArrayLike, lmbda: float) -> Array:
    """Undo :func:`box_cox` for a given ``lmbda``."""
    return _apply(z, _spec.power("inv_box_cox", float(lmbda)))


def yeo_johnson(y: ArrayLike, lmbda: float | str = "mle") -> tuple[Array, float]:
    """Yeo-Johnson transform, the Box-Cox extension that takes zero and
    negative values.

    Returns ``(transformed, lmbda)``. ``lmbda`` is a number, ``"mle"``,
    or ``"pearsonr"``.
    """
    return _internal.transform(_series(y), json.dumps(_spec.power("yeo_johnson", lmbda)))


def inv_yeo_johnson(z: ArrayLike, lmbda: float) -> Array:
    """Undo :func:`yeo_johnson` for a given ``lmbda``."""
    return _apply(z, _spec.power("inv_yeo_johnson", float(lmbda)))


# ---- differencing ----------------------------------------------------------


def difference(y: ArrayLike, d: int = 1) -> Array:
    """Difference ``d`` times: ``y[t] - y[t-1]``. The result is ``d``
    values shorter, as with ``numpy.diff(y, n=d)``."""
    return _apply(y, _spec.transform("difference", d=int(d)))


def seasonal_difference(y: ArrayLike, period: int | None = None, d: int = 1) -> Array:
    """Seasonally difference ``d`` times: ``y[t] - y[t-period]``. The
    result is ``d * period`` values shorter."""
    return _apply(y, _spec.transform("seasonal_difference", period=resolve_period(y, period), d=int(d)))


# ---- gap filling -----------------------------------------------------------


def forward_fill(y: ArrayLike) -> Array:
    """Replace each NaN with the last value before it. NaNs at the
    start stay."""
    return _apply(y, _spec.transform("forward_fill"))


def backward_fill(y: ArrayLike) -> Array:
    """Replace each NaN with the next value after it. NaNs at the end
    stay. This looks ahead, so keep it away from test data."""
    return _apply(y, _spec.transform("backward_fill"))


def linear_interpolate(y: ArrayLike) -> Array:
    """Fill each run of NaNs with a straight line between its
    neighbours. A gap at either end takes the nearest value."""
    return _apply(y, _spec.transform("linear_interpolate"))


# ---- smoothing -------------------------------------------------------------


def sma(y: ArrayLike, window: int) -> Array:
    """Centred moving average. The first and last ``window // 2``
    values are NaN. An even window uses the 2×MA form, as classical
    decomposition does."""
    return _apply(y, _spec.transform("sma", window=int(window)))


def ewma(
    y: ArrayLike,
    alpha: float | None = None,
    *,
    span: float | None = None,
    half_life: float | None = None,
) -> Array:
    """Exponentially weighted moving average, starting at the first
    value. Matches pandas' ``ewm(..., adjust=False).mean()``.

    Give one of ``alpha`` (the smoothing factor, in ``(0, 1]``),
    ``span`` (``alpha = 2 / (span + 1)``), or ``half_life``.
    """
    return _apply(y, _spec.ewma(alpha, span, half_life))


def loess(
    y: ArrayLike, span: float, *, degree: int = 1, timestamps: ArrayLike | None = None
) -> Array:
    """LOESS smoother. ``span`` is the fraction of the points used in
    each local fit, in ``(0, 1]``. ``degree`` is 0, 1, or 2.
    Supply strictly increasing numeric timestamps to weight by elapsed time.
    """
    if timestamps is not None:
        return _internal.loess_timed(_series(y), _series(timestamps), span, degree)
    return _apply(y, _spec.transform("loess", span=float(span), degree=int(degree)))


# ---- trend and season ------------------------------------------------------


def detrend(y: ArrayLike, degree: int = 1) -> Array:
    """Subtract a least-squares polynomial trend. ``degree=1`` matches
    ``scipy.signal.detrend``."""
    return _apply(y, _spec.transform("detrend", degree=int(degree)))


def deseasonalize(y: ArrayLike, period: int | None = None, *, mode: str = "additive") -> Array:
    """Remove the seasonal pattern that classical decomposition finds.
    ``mode`` is ``"additive"`` (subtract it) or ``"multiplicative"``
    (divide by it)."""
    return _apply(y, _spec.transform("deseasonalize", period=resolve_period(y, period), mode=mode))


# ---- fitted transforms -----------------------------------------------------


class _FittedTransform:
    """Shared ``fit`` / ``transform`` / ``inverse_transform``."""

    def __init__(self) -> None:
        self._fitted: Any = None
        self._params: dict[str, Any] = {}

    def _spec(self) -> _spec.Spec:
        raise NotImplementedError

    def fit(self: _T, y: ArrayLike) -> _T:
        """Learn the transform's parameters from ``y``. Returns ``self``."""
        self._fitted = _internal.fit_transformer(_series(y), json.dumps(self._spec()))
        self._params = self._fitted.params()
        return self

    def _state(self) -> Any:
        if self._fitted is None:
            raise ValueError(f"this {type(self).__name__} is not fitted yet; call `fit` first")
        return self._fitted

    def _param(self, name: str) -> Any:
        self._state()
        return self._params[name]

    def transform(self, y: ArrayLike) -> Array:
        """Apply the fitted transform to ``y``."""
        return self._state().transform(_series(y))

    def inverse_transform(self, z: ArrayLike) -> Array:
        """Undo the transform."""
        return self._state().inverse_transform(_series(z))

    def fit_transform(self, y: ArrayLike) -> Array:
        """``fit(y)`` then ``transform(y)``."""
        return self.fit(y).transform(y)

    def __repr__(self) -> str:
        shown = ", ".join(
            f"{k}={v!r}" for k, v in self._params.items() if not isinstance(v, np.ndarray)
        )
        return f"{type(self).__name__}({shown})" if self._fitted else f"{type(self).__name__}()"


class _ForecastInverse(_FittedTransform):
    def inverse_forecast(self, z: ArrayLike) -> Array:
        """Map forecasts made on the transformed scale back to the
        original units. ``z[0]`` is the first step after the end of the
        fitted series."""
        return self._state().inverse_forecast(_series(z))


class StandardScaler(_FittedTransform):
    """Subtract the mean and divide by the sample standard deviation
    (``ddof=1``), both learned by ``fit``."""

    def _spec(self) -> _spec.Spec:
        return _spec.transform("standardize")

    @property
    def mean(self) -> float:
        return self._param("mean")

    @property
    def std_dev(self) -> float:
        return self._param("std_dev")


class MinMaxScaler(_FittedTransform):
    """Rescale so the fitted series spans ``[0, 1]``."""

    def _spec(self) -> _spec.Spec:
        return _spec.transform("min_max_scale")

    @property
    def min(self) -> float:
        return self._param("min")

    @property
    def max(self) -> float:
        return self._param("max")


class RobustScaler(_FittedTransform):
    """Subtract the median and divide by a quantile range, the
    interquartile range by default. Matches scikit-learn's
    ``RobustScaler``."""

    def __init__(self, quantile_range: tuple[float, float] = (0.25, 0.75)) -> None:
        super().__init__()
        self.quantile_range = (float(quantile_range[0]), float(quantile_range[1]))

    def _spec(self) -> _spec.Spec:
        lower, upper = self.quantile_range
        return _spec.transform("robust_scale", lower=lower, upper=upper)

    @property
    def center(self) -> float:
        """The fitted median."""
        return self._param("center")

    @property
    def scale(self) -> float:
        """The fitted quantile range."""
        return self._param("scale")


class QuantileTransformer(_FittedTransform):
    """Map values through the fitted series' empirical distribution,
    onto a uniform or a normal one. ``n_quantiles`` caps the number of
    landmarks kept."""

    def __init__(self, output: str = "uniform", n_quantiles: int = 1000) -> None:
        super().__init__()
        self.output = output
        self.n_quantiles = int(n_quantiles)

    def _spec(self) -> _spec.Spec:
        return _spec.transform(
            "quantile_transform", output=self.output, n_quantiles=self.n_quantiles
        )

    @property
    def quantiles(self) -> np.ndarray:
        """The fitted landmarks, ascending."""
        return self._param("quantiles")


class BoxCox(_FittedTransform):
    """Box-Cox transform with a lambda fixed at ``fit``. ``lmbda`` is a
    number or an estimator, as in :func:`box_cox`."""

    def __init__(self, lmbda: float | str = "mle", *, period: int = 0) -> None:
        super().__init__()
        self._lmbda = lmbda
        self._period = int(period)

    def _spec(self) -> _spec.Spec:
        return _spec.power("box_cox", self._lmbda, self._period)

    @property
    def lmbda(self) -> float:
        """The lambda in use."""
        return self._param("lmbda")


class YeoJohnson(_FittedTransform):
    """Yeo-Johnson transform with a lambda fixed at ``fit``."""

    def __init__(self, lmbda: float | str = "mle") -> None:
        super().__init__()
        self._lmbda = lmbda

    def _spec(self) -> _spec.Spec:
        return _spec.power("yeo_johnson", self._lmbda)

    @property
    def lmbda(self) -> float:
        """The lambda in use."""
        return self._param("lmbda")


class Differencer(_ForecastInverse):
    """Differencing of order ``d`` that can be undone.

    ``inverse_transform`` rebuilds the fitted series from its
    differences. ``inverse_forecast`` integrates forecasts of the
    differences into forecasts of the series.
    """

    def __init__(self, d: int = 1) -> None:
        super().__init__()
        self._d = int(d)

    def _spec(self) -> _spec.Spec:
        return _spec.transform("difference", d=self._d)

    @property
    def d(self) -> int:
        return self._d


class SeasonalDifferencer(_ForecastInverse):
    """Seasonal differencing at lag ``period`` that can be undone. See
    :class:`Differencer`."""

    def __init__(self, period: int, d: int = 1) -> None:
        super().__init__()
        self._period = int(period)
        self._d = int(d)

    def _spec(self) -> _spec.Spec:
        return _spec.transform("seasonal_difference", period=self._period, d=self._d)

    @property
    def period(self) -> int:
        return self._period

    @property
    def d(self) -> int:
        return self._d


class Detrender(_ForecastInverse):
    """A polynomial time trend that can be removed and put back.
    ``inverse_forecast`` adds the extrapolated trend to forecasts of
    the detrended series."""

    def __init__(self, degree: int = 1) -> None:
        super().__init__()
        self._degree = int(degree)

    def _spec(self) -> _spec.Spec:
        return _spec.transform("detrend", degree=self._degree)

    @property
    def degree(self) -> int:
        return self._degree

    def trend(self, start: int = 0, length: int = 1) -> Array:
        """The fitted trend at time ``start`` and the ``length - 1``
        steps after it. Time 0 is the first fitted value. Times past
        the fitted series extrapolate."""
        return self._state().trend(int(start), int(length))


class Deseasonalizer(_ForecastInverse):
    """A seasonal pattern that can be removed and put back.
    ``inverse_forecast`` carries the pattern's phase on from the end of
    the fitted series."""

    def __init__(self, period: int, *, mode: str = "additive") -> None:
        super().__init__()
        self._period = int(period)
        self._mode = mode

    def _spec(self) -> _spec.Spec:
        return _spec.transform("deseasonalize", period=self._period, mode=self._mode)

    @property
    def period(self) -> int:
        return self._period

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def seasonal_indices(self) -> np.ndarray:
        """The fitted pattern, one value per phase, starting at the
        phase of the first fitted value."""
        return self._param("seasonal_indices")


__all__ = [
    "BoxCox",
    "Deseasonalizer",
    "Detrender",
    "Differencer",
    "MinMaxScaler",
    "QuantileTransformer",
    "RobustScaler",
    "SeasonalDifferencer",
    "StandardScaler",
    "YeoJohnson",
    "backward_fill",
    "box_cox",
    "center",
    "deseasonalize",
    "detrend",
    "difference",
    "ewma",
    "forward_fill",
    "inv_box_cox",
    "inv_yeo_johnson",
    "linear_interpolate",
    "loess",
    "min_max_scale",
    "quantile_transform",
    "robust_scale",
    "seasonal_difference",
    "sma",
    "standardize",
    "yeo_johnson",
]

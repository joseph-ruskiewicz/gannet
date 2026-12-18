"""Statistical and spectral kernels shared with Gannet’s Rust API."""

from __future__ import annotations
import json
from collections.abc import Iterable
import numpy as np
from numpy.typing import ArrayLike, NDArray
from gannet_ts import _internal
from gannet_ts._common import Array, _series


def _numeric(y: ArrayLike, op: str, **params: object) -> Array:
    return _internal.numeric(_series(y), json.dumps(dict(op=op, **params)))


def mean(y: ArrayLike) -> float:
    """Compute the mean of a series."""
    return float(_numeric(y, "mean")[0])


def median(y: ArrayLike) -> float:
    """Compute the median of a series."""
    return float(_numeric(y, "median")[0])


def variance(y: ArrayLike, ddof: int = 1) -> float:
    """Compute the variance of a series."""
    return float(_numeric(y, "variance", ddof=ddof)[0])


def std_dev(y: ArrayLike, ddof: int = 1) -> float:
    """Compute the std dev of a series."""
    return float(_numeric(y, "std_dev", ddof=ddof)[0])


def skewness(y: ArrayLike) -> float:
    """Compute the skewness of a series."""
    return float(_numeric(y, "skewness")[0])


def kurtosis(y: ArrayLike) -> float:
    """Compute the kurtosis of a series."""
    return float(_numeric(y, "kurtosis")[0])


def quantile(y: ArrayLike, q: float) -> float:
    """Compute the quantile of a series."""
    return float(_numeric(y, "quantile", q=q)[0])


def quantiles(y: ArrayLike, qs: Iterable[float]) -> Array:
    """Compute the quantiles of a series."""
    return _numeric(y, "quantiles", qs=list(qs))


def loess_at(
    y: ArrayLike, x: float, span: float, degree: int = 1, *, timestamps: ArrayLike | None = None
) -> float:
    """Evaluate LOESS at x in timestamp units or, by default, row positions."""
    if timestamps is not None:
        return float(_internal.loess_timed(_series(y), _series(timestamps), span, degree, x)[0])
    return float(_numeric(y, "loess_at", x=x, span=span, degree=degree)[0])


def catch_feature(y: ArrayLike, name: str) -> float:
    """Evaluate a single catch22 or catch24 feature by short or full name."""
    return float(_numeric(y, "catch_feature", name=name)[0])


def dn_histogram_mode(y: ArrayLike, bins: int = 5) -> float:
    """Histogram mode on the supplied values, without standardization."""
    return float(_numeric(y, "dn_histogram_mode", bins=bins)[0])


def welch_centroid(y: ArrayLike) -> float:
    """Welch spectral centroid on the supplied values."""
    return float(_numeric(y, "welch_centroid")[0])


def rolling_sum(y: ArrayLike, window: int) -> Array:
    """Trailing sum with NaN for incomplete windows."""
    return _numeric(y, "rolling_sum", window=window)


def rolling_mean(y: ArrayLike, window: int) -> Array:
    """Trailing mean with NaN for incomplete windows."""
    return _numeric(y, "rolling_mean", window=window)


def rolling_min(y: ArrayLike, window: int) -> Array:
    """Trailing min with NaN for incomplete windows."""
    return _numeric(y, "rolling_min", window=window)


def rolling_max(y: ArrayLike, window: int) -> Array:
    """Trailing max with NaN for incomplete windows."""
    return _numeric(y, "rolling_max", window=window)


def rolling_median(y: ArrayLike, window: int) -> Array:
    """Trailing median with NaN for incomplete windows."""
    return _numeric(y, "rolling_median", window=window)


def rolling_std(y: ArrayLike, window: int, ddof: int = 1) -> Array:
    """Trailing std with NaN for incomplete windows."""
    return _numeric(y, "rolling_std", window=window, ddof=ddof)


def rolling_var(y: ArrayLike, window: int, ddof: int = 1) -> Array:
    """Trailing var with NaN for incomplete windows."""
    return _numeric(y, "rolling_var", window=window, ddof=ddof)


def rolling_quantile(y: ArrayLike, window: int, q: float) -> Array:
    """Trailing quantile with NaN for incomplete windows."""
    return _numeric(y, "rolling_quantile", window=window, q=q)


def rfft(y: ArrayLike) -> NDArray[np.complex128]:
    """Real FFT, returning complex bins."""
    return _numeric(y, "rfft").view(np.complex128)


def irfft(y: ArrayLike, n: int) -> Array:
    """Reconstruct n real observations from the complex spectrum."""
    values = np.ascontiguousarray(y, dtype=np.complex128)
    if values.ndim != 1:
        raise ValueError("expected a one-dimensional spectrum")
    return _numeric(values.view(np.float64), "irfft", n=n)


def rfftfreq(n: int, fs: float = 1.0) -> Array:
    """Frequencies of the real FFT bins at sampling frequency fs."""
    return _internal.frequencies(n, fs)

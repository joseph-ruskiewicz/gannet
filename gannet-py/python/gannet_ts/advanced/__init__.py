"""Subsequence features, multivariate forecasts, streaming and optional adapters."""

from typing import NamedTuple
import numpy as np
from .. import _internal
from ._validation import data, positive
from ._multivariate import VectorFit, var, vecm, reconcile
from ._stream import OnlineBaseline, OnlineSES, Garch, garch
from ._adapters import tbats_forecast, chronos_forecast

__all__ = [
    "MiniRocket",
    "MatrixProfile",
    "matrix_profile",
    "reconcile",
    "VectorFit",
    "var",
    "vecm",
    "OnlineBaseline",
    "OnlineSES",
    "Garch",
    "garch",
    "tbats_forecast",
    "chronos_forecast",
]


class MatrixProfile(NamedTuple):
    """Distances and zero-based nearest neighbor offsets, one per window."""

    distances: np.ndarray
    indices: np.ndarray


def matrix_profile(y, window):
    """Z-normalized self-join excluding offsets up to ceil(window / 4)."""
    return MatrixProfile(
        *_internal.matrix_profile(
            np.ascontiguousarray(data(y)), positive(window, "window")
        )
    )


class MiniRocket:
    """Fit univariate MiniROCKET on equal-length training rows.

    Features round down to a multiple of 84. Apply the fitted transform to
    both training and held-out rows before fitting a linear classifier.
    """

    def __init__(self, x, *, features=10000, seed=0):
        self._fit = _internal.MiniRocket(
            data(x, 2), positive(features, "features"), seed
        )

    def transform(self, x):
        """One proportion per feature per row."""
        return self._fit.transform(data(x, 2))

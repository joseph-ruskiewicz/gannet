"""Constant-space level and conditional variance forecasts."""

from dataclasses import dataclass
import math
import numpy as np

from .. import _internal
from .._common import Forecast
from ._validation import data, positive


class OnlineSES:
    """Simple exponential smoothing with fixed alpha and a first-value start."""

    def __init__(self, alpha: float):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.count = 0
        self.level = 0.0

    def update(self, value: float):
        """Assimilate one observation and return the updated level."""
        if not math.isfinite(value):
            raise ValueError("expected a finite observation")
        self.level = (
            float(value)
            if not self.count
            else (1 - self.alpha) * self.level + self.alpha * float(value)
        )
        self.count += 1
        return self.level

    def forecast(self, steps):
        """Repeat the current level without advancing the stream."""
        if not self.count:
            raise ValueError("update with an observation first")
        return np.full(positive(steps), self.level)


@dataclass
class Garch:
    """Zero-mean GARCH(1,1) state. Variance is the next conditional variance."""

    omega: float
    alpha: float
    beta: float
    variance: float

    def __post_init__(self):
        if not (
            0 < self.omega < math.inf
            and 0 < self.variance < math.inf
            and self.alpha >= 0
            and self.beta >= 0
            and self.alpha + self.beta < 1
        ):
            raise ValueError(
                "need positive finite omega and variance, nonnegative alpha and beta summing to less than one"
            )

    def update(self, innovation):
        """Incorporate a centered return, keeping fitted coefficients fixed."""
        v = (
            self.omega
            + self.alpha * float(innovation) * float(innovation)
            + self.beta * self.variance
        )
        if not math.isfinite(v):
            raise ValueError("nonfinite conditional variance")
        self.variance = v
        return v

    def forecast(self, steps):
        """Return variances, not standard deviations."""
        result = np.empty(positive(steps))
        result[0] = self.variance
        for i in range(1, len(result)):
            result[i] = self.omega + (self.alpha + self.beta) * result[i - 1]
        return result


def garch(innovations):
    """Fit a stationary zero-mean Gaussian GARCH(1,1) by maximum likelihood.

    Pass centered returns or residuals. The optional SciPy dependency is
    needed only for training. Initial variances use a decaying backcast.
    """
    x = data(innovations)
    if len(x) < 10 or np.ptp(x) == 0:
        raise ValueError("need at least ten nonconstant innovations")
    from scipy.optimize import minimize
    from scipy.signal import lfilter

    scale = np.mean(x * x)
    if not 0 < scale < np.inf:
        raise ValueError("rescale innovations before fitting")
    squares = x * x / scale
    initial = squares[:75]
    start = np.average(initial, weights=0.94 ** np.arange(len(initial)))

    def path(params):
        w, a, b = params
        # The first value uses the backcast for both missing lags.
        return lfilter([1.0], [1.0, -b], w + a * np.r_[start, squares], zi=[b * start])[
            0
        ]

    def loss(params):
        h = path(params)[:-1]
        return 0.5 * np.sum(np.log(h) + squares / h)

    result = minimize(
        loss,
        [0.05, 0.05, 0.9],
        method="SLSQP",
        bounds=[(1e-10, None), (0.0, 1.0), (0.0, 1.0)],
        constraints={"type": "ineq", "fun": lambda p: 1.0 - 1e-8 - p[1] - p[2]},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"GARCH fit failed: {result.message}")
    w, a, b = result.x
    return Garch(w * scale, a, b, path(result.x)[-1] * scale)


class OnlineBaseline:
    """Update a naive, seasonal_naive, drift or historic_average model.

    Supply period only for seasonal_naive. Memory stays bounded to one
    season and forecasts include the same Gaussian bounds as batch fits.
    """

    def __init__(self, method, *, period=None):
        self._state = _internal.OnlineBaseline(
            method, None if period is None else positive(period, "period")
        )

    @property
    def count(self):
        """Number of observations processed."""
        return self._state.count

    def update(self, value):
        """Accept a single observation."""
        self._state.update(value)

    def forecast(self, steps, *, level=95.0):
        """Return point forecasts and intervals without advancing the stream."""
        if not 0 < level < 100:
            raise ValueError("level must be between 0 and 100")
        return Forecast(*self._state.forecast(positive(steps), 1 - level / 100))

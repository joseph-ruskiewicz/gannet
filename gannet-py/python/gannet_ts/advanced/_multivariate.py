"""Linear reconciliation and multivariate time-series regressions."""

from dataclasses import dataclass
import numpy as np

from ._validation import data, positive


def reconcile(forecasts, summing, *, method="projection", covariance=None):
    """Return coherent forecasts in summing-matrix row order.

    Rows are nodes, columns are horizons. Projection accepts all nodes and
    minimizes squared adjustments (MinT if a positive definite forecast-error
    covariance is supplied). Bottom-up accepts just the bottom-level rows,
    in summing-matrix column order. A single horizon may be a vector.
    """
    s = data(summing, 2)
    f = np.asarray(forecasts, dtype=float)
    if f.ndim not in (1, 2) or not f.size or not np.isfinite(f).all():
        raise ValueError("expected finite forecasts, one row per series")
    if method == "bottom_up":
        if covariance is not None or len(f) != s.shape[1]:
            raise ValueError("bottom_up needs bottom forecasts and no covariance")
        return s @ f
    if method != "projection" or len(f) != len(s):
        raise ValueError("projection needs one forecast per node")
    design = s
    if covariance is not None:
        w = data(covariance, 2)
        if w.shape != (len(s), len(s)) or not np.allclose(w, w.T):
            raise ValueError("covariance must be symmetric with one row per node")
        try:
            factor = np.linalg.cholesky(w)
        except np.linalg.LinAlgError as e:
            raise ValueError("covariance must be positive definite") from e
        design = np.linalg.solve(factor, s)
        f = np.linalg.solve(factor, f)
    return s @ _solve(design, f)


def _solve(a, b):
    coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != a.shape[1]:
        raise ValueError("rank deficient design")
    return coeff


@dataclass(frozen=True)
class VectorFit:
    """Rows of coefficients are intercept then lag blocks, newest first.

    For VECM, the intercept and lag blocks act on changes, and
    previous_level @ impact is the error correction term.
    """

    coefficients: np.ndarray
    history: np.ndarray
    residuals: np.ndarray
    impact: np.ndarray | None = None

    def forecast(self, steps):
        """Recursive point predictions in levels, shape (steps, series)."""
        y = self.history
        n, k = y.shape
        out = np.empty((n + positive(steps), k))
        out[:n] = y
        for i in range(n, len(out)):
            past = out[i - n : i]
            if self.impact is None:
                out[i] = np.r_[1.0, past[::-1].ravel()] @ self.coefficients
            else:
                changes = np.diff(past, axis=0)[::-1].ravel()
                out[i] = (
                    past[-1]
                    + past[-1] @ self.impact
                    + np.r_[1.0, changes] @ self.coefficients
                )
        return out[n:]


def _sample(y, lags):
    x = data(y, 2)
    p = positive(lags, "lags")
    n, k = x.shape
    if k < 2 or n - p <= k * p + 1:
        raise ValueError(
            "need multiple variables and more observations than regression parameters"
        )
    return x, p


def _design(y, p):
    return np.column_stack(
        [np.ones(len(y) - p)] + [y[p - j : len(y) - j] for j in range(1, p + 1)]
    )


def var(y, *, lags=1):
    """Fit a VAR(p) with unrestricted intercept. Rows are observations."""
    x, p = _sample(y, lags)
    a = _design(x, p)
    b = _solve(a, x[p:])
    return VectorFit(b, x[-p:].copy(), x[p:] - a @ b)


def vecm(y, *, lags=2, rank=1):
    """Johansen reduced-rank regression with an unrestricted intercept.

    lags counts lags in levels, hence lags-1 lags of differences.
    Choose cointegration rank externally. Full rank is equivalent to VAR.
    """
    x, p = _sample(y, lags)
    r = positive(rank, "rank")
    if r > x.shape[1]:
        raise ValueError("rank exceeds number of variables")
    dy = np.diff(x, axis=0)
    z = _design(dy, p - 1)
    target = dy[p - 1 :]
    levels = x[p - 1 : -1]

    # Partial out the intercept and short-run effects. The left singular
    # vectors of the whitened cross-product select the cointegrating space.
    def residual(a):
        return a - z @ _solve(z, a)

    a, b = residual(levels), residual(target)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < x.shape[1]:
        raise ValueError("singular VECM residual covariance")
    qa, ra = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    u, _, _ = np.linalg.svd(qa.T @ qb)
    beta = np.linalg.solve(ra, u[:, :r])
    impact = beta @ _solve(a @ beta, b)
    short = _solve(z, target - levels @ impact)
    return VectorFit(short, x[-p:].copy(), target - levels @ impact - z @ short, impact)

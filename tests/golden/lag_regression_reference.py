"""Reference values for gannet::models::lag_regression, from statsmodels
AutoReg (conditional least squares on the lagged series).

Interval widths are reported relative to the one-step width, which
removes the choice of variance estimator: AutoReg divides the residual
sum of squares by the number of rows, gannet by the residual degrees of
freedom.
"""
import numpy as np
from statsmodels.tsa.ar_model import AutoReg


def lcg(n, seed):
    x = seed; out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(x / 2147483648.0 - 0.5)
    return np.array(out)


def series(n=120, seed=1):
    e = lcg(n, seed); y = np.zeros(n)
    for t in range(n):
        y[t] = 5.0 + (0.5 * y[t - 1] if t >= 1 else 0) - (0.2 * y[t - 2] if t >= 2 else 0) \
            + (0.3 * y[t - 12] if t >= 12 else 0) + e[t]
    return y


def exog(n, seed=7):
    return np.column_stack([lcg(n, seed), np.sin(np.arange(n) / 3.0)])


def show(name, values):
    print(f"const {name}: &[f64] = &{[float(v) for v in np.atleast_1d(values)]!r};")


def case(name, y, lags, trend="c", x=None, x_future=None, steps=10):
    r = AutoReg(y, lags=lags, trend=trend, exog=x).fit()
    n = len(y)
    pred = r.get_prediction(start=n, end=n + steps - 1, exog_oos=x_future)
    half = (pred.conf_int(alpha=0.05)[:, 1] - pred.conf_int(alpha=0.05)[:, 0]) / 2
    show(f"{name}_PARAMS", r.params)
    show(f"{name}_SSE", float((r.resid ** 2).sum()))
    show(f"{name}_FORECAST", pred.predicted_mean)
    show(f"{name}_VAR_RATIO", (half / half[0]) ** 2)


if __name__ == "__main__":
    y = series()
    case("AR2", y, 2)
    case("SPARSE", y, [1, 2, 12])
    case("AR3_NC", y - y.mean(), 3, trend="n")
    x = exog(len(y) + 10)
    case("EXOG", y, [1, 12], x=x[:len(y)], x_future=x[len(y):])
    show("Y_MEAN", y.mean())

    # Trend and seasonal dummies. AutoReg orders its parameters
    # [const, trend, seasonal.., lags..]; gannet puts the lags first.
    n = len(y)
    ys = y + 0.02 * np.arange(n) + np.tile([0.0, 0.8, -0.5, 0.3], n // 4)
    r = AutoReg(ys, lags=2, trend="ct", seasonal=True, period=4).fit()
    p = r.params
    show("TIME_PARAMS", [p[0], p[5], p[6], p[1], p[2], p[3], p[4]])
    show("TIME_SSE", float((r.resid ** 2).sum()))
    show("TIME_FORECAST", r.predict(start=n, end=n + 9))

    # Fourier terms: the same column space whatever the phase, so
    # forecasts and the residual sum of squares are comparable.
    from statsmodels.tsa.deterministic import DeterministicProcess
    yf = y + 1.5 * np.sin(2 * np.pi * np.arange(n) / 12.0) + 0.7 * np.cos(4 * np.pi * np.arange(n) / 12.0)
    dp = DeterministicProcess(np.arange(n), constant=True, period=12, fourier=2)
    r = AutoReg(yf, lags=1, trend="n", deterministic=dp).fit()
    show("FOURIER_SSE", float((r.resid ** 2).sum()))
    show("FOURIER_FORECAST", r.predict(start=n, end=n + 9))

    # Lasso over twelve lags, from scikit-learn on the lag columns.
    from sklearn.linear_model import Lasso
    lags = np.column_stack([y[12 - k:n - k] for k in range(1, 13)])
    r = Lasso(alpha=0.01, tol=1e-15, max_iter=1_000_000).fit(lags, y[12:])
    show("LASSO_LAGS", [r.intercept_, *r.coef_])

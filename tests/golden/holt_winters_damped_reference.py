"""Reference values for damped-trend Holt-Winters and its prediction
intervals, from statsmodels.

Everything comes from ETSModel with additive errors, the starting state
pinned to gannet's textbook values, and the smoothing parameters fixed.
The interval widths are reported relative to the one-step width, which
removes the choice of variance estimator.

The older holtwinters.ExponentialSmoothing class is not used: with a
seasonal term its forecast at horizon h = m differs from ETSModel and
from the recursion written out by hand.

gannet updates the seasonal index from the new level, as R's HoltWinters
does: s_t = gamma * (y_t - l_t) + (1 - gamma) * s_{t-m}. statsmodels
updates it from the previous level, so the same model has
gamma_sm = gamma * (1 - alpha) there. ETSModel also takes the trend
parameter in ETS form, beta_ets = alpha * beta.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.exponential_smoothing.ets import ETSModel


def lcg(n, seed):
    x = seed; out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(x / 2147483648.0 - 0.5)
    return np.array(out)


def series(n, m, seed):
    t = np.arange(n)
    return 20 + 0.3 * t + 4 * np.sin(2 * np.pi * t / m) + 2 * lcg(n, seed)


def init(y, m, trend, seasonal):
    if seasonal:
        a, b = y[:m].mean(), y[m:2 * m].mean()
        return a, ((b - a) / m if trend else 0.0), y[:m] - a
    return y[0], ((y[1] - y[0]) if trend else 0.0), None


def case(name, n, m, seed, alpha, beta, gamma, phi, steps=8):
    y = series(n, m, seed)
    trend, seasonal = beta > 0, gamma > 0
    damped = trend and phi < 1
    l0, b0, s0 = init(y, m, trend, seasonal)
    ekw = dict(error="add", initialization_method="known", initial_level=l0)
    params = [alpha]
    if trend:
        ekw.update(trend="add", damped_trend=damped, initial_trend=b0)
        params.append(alpha * beta)
    if seasonal:
        ekw.update(seasonal="add", seasonal_periods=m, initial_seasonal=s0)
        params.append(gamma * (1 - alpha))
    if damped:
        params.append(phi)
    model = ETSModel(pd.Series(y), **ekw)
    with model.fix_params(dict(zip(model.param_names[:len(params)], params))):
        res = model.fit(disp=False)
    fc = np.asarray(res.forecast(steps))
    sse = float(((y - np.asarray(res.fittedvalues)) ** 2).sum())
    frame = res.get_prediction(start=n, end=n + steps - 1).summary_frame(alpha=0.05)
    half = (frame["pi_upper"] - frame["pi_lower"]).values / 2
    ratio = (half / half[0]) ** 2
    print(f'// {name}')
    print(f'({n}, {m}, {seed}, {alpha}, {beta}, {gamma}, {phi}, {sse!r},')
    print(f' &{[float(v) for v in fc]!r},')
    print(f' &{[float(v) for v in ratio]!r}),')


if __name__ == "__main__":
    case("ses", 60, 4, 1, 0.3, 0.0, 0.0, 1.0)
    case("holt", 60, 4, 2, 0.4, 0.2, 0.0, 1.0)
    case("damped holt", 60, 4, 3, 0.4, 0.2, 0.0, 0.9)
    case("additive holt-winters", 72, 12, 4, 0.3, 0.1, 0.2, 1.0, steps=14)
    case("damped additive holt-winters", 72, 12, 5, 0.3, 0.1, 0.2, 0.85, steps=14)
    case("seasonal, no trend", 48, 4, 6, 0.5, 0.0, 0.3, 1.0)
